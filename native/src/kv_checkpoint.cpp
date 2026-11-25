#include "inkling/kv_checkpoint.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <random>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace inkling {
namespace {

constexpr std::uint8_t kMagic[8] = {'I', 'N', 'K', 'V', '0', '0', '0', '1'};
constexpr std::uint32_t kFlagHasMedia = 1u << 0u;
constexpr std::uint32_t kKnownFlags = kFlagHasMedia;

#pragma pack(push, 1)
struct DiskHeaderV1 {
  std::uint8_t magic[8];
  std::uint32_t schema_version;
  std::uint32_t flags;
  std::uint8_t producer_pack_sha256[32];
  std::uint32_t backend_id;
  std::uint32_t backend_layout_version;
  std::uint32_t act_dtype;
  std::uint32_t swa_type_k;
  std::uint32_t swa_type_v;
  std::uint32_t full_type_k;
  std::uint32_t full_type_v;
  std::uint32_t max_ctx_at_save;
  std::uint32_t pos;
  std::uint8_t prompt_sha256[32];
  std::uint8_t namespace_sha256[32];
  double rms_norm_eps;
  std::uint32_t log_scaling_n_floor;
  double log_scaling_alpha;
  double final_logit_softcapping;
  std::uint32_t loop_core_start;
  std::uint32_t loop_core_end;
  std::uint32_t loop_num_passes;
  std::uint32_t attn_res_block_size;
  std::uint32_t sconv_kernel_size;
  std::uint64_t swa_positions_count;
  std::uint64_t swa_kv_bytes_count;
  std::uint64_t full_positions_count;
  std::uint64_t full_kv_bytes_count;
  std::uint64_t loop_conv_state_bytes_count;
  std::uint64_t boundary_logits_count;
  std::uint8_t payload_sha256[32];
};
#pragma pack(pop)

static_assert(sizeof(DiskHeaderV1) == 276, "DiskHeaderV1 size must match wire layout");

bool is_all_zero(const Sha256Digest& d) noexcept {
  for (std::uint8_t b : d) {
    if (b != 0) return false;
  }
  return true;
}

bool write_all(int fd, const void* data, std::size_t len, std::int64_t max_bytes,
               std::int64_t* written_total, std::string* err) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::size_t off = 0;
  while (off < len) {
    std::size_t to_write = len - off;
    if (max_bytes >= 0) {
      if (*written_total >= max_bytes) {
        if (err) *err = "injected write failure after max_bytes";
        return false;
      }
      const std::size_t allow = static_cast<std::size_t>(max_bytes - *written_total);
      if (allow == 0) {
        if (err) *err = "injected write failure";
        return false;
      }
      to_write = std::min(to_write, allow);
    }
    const ssize_t n = ::write(fd, p + off, to_write);
    if (n < 0) {
      if (errno == EINTR) continue;
      if (err) *err = std::string("write failed: ") + std::strerror(errno);
      return false;
    }
    off += static_cast<std::size_t>(n);
    *written_total += n;
  }
  return true;
}

bool read_exact_fd(int fd, void* dst, std::size_t len, std::string* err) {
  auto* p = static_cast<std::uint8_t*>(dst);
  std::size_t off = 0;
  while (off < len) {
    const ssize_t n = ::read(fd, p + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      if (err) *err = std::string("read failed: ") + std::strerror(errno);
      return false;
    }
    if (n == 0) {
      if (err) *err = "unexpected EOF reading checkpoint";
      return false;
    }
    off += static_cast<std::size_t>(n);
  }
  return true;
}

std::string make_unique_temp_path(const std::string& out_path) {
  static std::atomic<std::uint64_t> seq{0};
  const std::uint64_t s = seq.fetch_add(1, std::memory_order_relaxed);
  const auto tid_hash = std::hash<std::thread::id>{}(std::this_thread::get_id());
  std::random_device rd;
  const std::uint64_t r = (static_cast<std::uint64_t>(rd()) << 32u) ^ static_cast<std::uint64_t>(rd()) ^
                          (static_cast<std::uint64_t>(tid_hash) + s);
  char buf[64];
  std::snprintf(buf, sizeof(buf), ".tmp.%ld.%llu.%016llx",
                static_cast<long>(::getpid()),
                static_cast<unsigned long long>(tid_hash),
                static_cast<unsigned long long>(r));
  return out_path + buf;
}

}  // namespace

inkling_status_t KvCheckpointStore::save_v1(const std::string& out_path,
                                            const KvCheckpointProducerIdentity& producer,
                                            const KvNumericalSettings& numerical,
                                            const KvStateSnapshot& state,
                                            std::string* out_err,
                                            std::string* out_temp_path,
                                            std::int64_t test_fail_after_bytes) {
  if (state.has_media) {
    if (out_err) *out_err = "kv_ckpt_v1 strictly rejects disk-media checkpoints through #827";
    return INKLING_ERR_MEDIA_CKPT_REJECTED_V1;
  }
  if (out_path.empty() || is_all_zero(producer.pack_sha256) || producer.max_ctx_at_save == 0) {
    if (out_err) *out_err = "save_v1: invalid out_path, pack_sha256, or max_ctx_at_save";
    return INKLING_ERR_INVALID_ARG;
  }

  Sha256Hasher payload_hasher;
  if (!state.swa_positions.empty()) {
    payload_hasher.update(state.swa_positions.data(),
                          state.swa_positions.size() * sizeof(std::int32_t));
  }
  if (!state.swa_kv_bytes.empty()) {
    payload_hasher.update(state.swa_kv_bytes.data(), state.swa_kv_bytes.size());
  }
  if (!state.full_positions.empty()) {
    payload_hasher.update(state.full_positions.data(),
                          state.full_positions.size() * sizeof(std::int32_t));
  }
  if (!state.full_kv_bytes.empty()) {
    payload_hasher.update(state.full_kv_bytes.data(), state.full_kv_bytes.size());
  }
  if (!state.loop_conv_state_bytes.empty()) {
    payload_hasher.update(state.loop_conv_state_bytes.data(), state.loop_conv_state_bytes.size());
  }
  if (!state.boundary_logits.empty()) {
    payload_hasher.update(state.boundary_logits.data(),
                          state.boundary_logits.size() * sizeof(float));
  }
  const Sha256Digest payload_digest = payload_hasher.finish();

  DiskHeaderV1 hdr{};
  std::memcpy(hdr.magic, kMagic, sizeof(kMagic));
  hdr.schema_version = 1;
  hdr.flags = 0;
  std::memcpy(hdr.producer_pack_sha256, producer.pack_sha256.data(), 32);
  hdr.backend_id = static_cast<std::uint32_t>(producer.backend_id);
  hdr.backend_layout_version = producer.backend_layout_version;
  hdr.act_dtype = static_cast<std::uint32_t>(producer.act_dtype);
  hdr.swa_type_k = static_cast<std::uint32_t>(producer.swa_type_k);
  hdr.swa_type_v = static_cast<std::uint32_t>(producer.swa_type_v);
  hdr.full_type_k = static_cast<std::uint32_t>(producer.full_type_k);
  hdr.full_type_v = static_cast<std::uint32_t>(producer.full_type_v);
  hdr.max_ctx_at_save = producer.max_ctx_at_save;
  hdr.pos = state.pos;
  std::memcpy(hdr.prompt_sha256, state.prompt_sha256.data(), 32);
  std::memcpy(hdr.namespace_sha256, state.namespace_sha256.data(), 32);
  hdr.rms_norm_eps = numerical.rms_norm_eps;
  hdr.log_scaling_n_floor = numerical.log_scaling_n_floor;
  hdr.log_scaling_alpha = numerical.log_scaling_alpha;
  hdr.final_logit_softcapping = numerical.final_logit_softcapping;
  hdr.loop_core_start = numerical.loop_core_start;
  hdr.loop_core_end = numerical.loop_core_end;
  hdr.loop_num_passes = numerical.loop_num_passes;
  hdr.attn_res_block_size = numerical.attn_res_block_size;
  hdr.sconv_kernel_size = numerical.sconv_kernel_size;
  hdr.swa_positions_count = state.swa_positions.size();
  hdr.swa_kv_bytes_count = state.swa_kv_bytes.size();
  hdr.full_positions_count = state.full_positions.size();
  hdr.full_kv_bytes_count = state.full_kv_bytes.size();
  hdr.loop_conv_state_bytes_count = state.loop_conv_state_bytes.size();
  hdr.boundary_logits_count = state.boundary_logits.size();
  std::memcpy(hdr.payload_sha256, payload_digest.data(), 32);

  const std::string tmp_path = make_unique_temp_path(out_path);
  if (out_temp_path) *out_temp_path = tmp_path;

  const int fd = ::open(tmp_path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
  if (fd < 0) {
    if (out_err) *out_err = std::string("open temp failed: ") + std::strerror(errno);
    return INKLING_ERR_IO;
  }

  auto cleanup_temp = [&]() {
    ::close(fd);
    ::unlink(tmp_path.c_str());
  };

  std::int64_t written = 0;
  bool ok = write_all(fd, &hdr, sizeof(hdr), test_fail_after_bytes, &written, out_err);
  if (ok && !state.swa_positions.empty()) {
    ok = write_all(fd, state.swa_positions.data(),
                   state.swa_positions.size() * sizeof(std::int32_t), test_fail_after_bytes,
                   &written, out_err);
  }
  if (ok && !state.swa_kv_bytes.empty()) {
    ok = write_all(fd, state.swa_kv_bytes.data(), state.swa_kv_bytes.size(),
                   test_fail_after_bytes, &written, out_err);
  }
  if (ok && !state.full_positions.empty()) {
    ok = write_all(fd, state.full_positions.data(),
                   state.full_positions.size() * sizeof(std::int32_t), test_fail_after_bytes,
                   &written, out_err);
  }
  if (ok && !state.full_kv_bytes.empty()) {
    ok = write_all(fd, state.full_kv_bytes.data(), state.full_kv_bytes.size(),
                   test_fail_after_bytes, &written, out_err);
  }
  if (ok && !state.loop_conv_state_bytes.empty()) {
    ok = write_all(fd, state.loop_conv_state_bytes.data(), state.loop_conv_state_bytes.size(),
                   test_fail_after_bytes, &written, out_err);
  }
  if (ok && !state.boundary_logits.empty()) {
    ok = write_all(fd, state.boundary_logits.data(),
                   state.boundary_logits.size() * sizeof(float), test_fail_after_bytes, &written,
                   out_err);
  }
  if (!ok) {
    cleanup_temp();
    return INKLING_ERR_IO;
  }
  if (::fsync(fd) != 0) {
    if (out_err) *out_err = std::string("fsync temp failed: ") + std::strerror(errno);
    cleanup_temp();
    return INKLING_ERR_IO;
  }
  if (::close(fd) != 0) {
    if (out_err) *out_err = std::string("close temp failed: ") + std::strerror(errno);
    ::unlink(tmp_path.c_str());
    return INKLING_ERR_IO;
  }
  if (::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
    if (out_err) *out_err = std::string("rename failed: ") + std::strerror(errno);
    ::unlink(tmp_path.c_str());
    return INKLING_ERR_IO;
  }

  std::filesystem::path parent = std::filesystem::path(out_path).parent_path();
  const std::string dir_str = parent.empty() ? std::string(".") : parent.string();
  const int dir_fd = ::open(dir_str.c_str(), O_RDONLY | O_DIRECTORY);
  if (dir_fd >= 0) {
    (void)::fsync(dir_fd);
    ::close(dir_fd);
  }
  return INKLING_OK;
}

inkling_status_t KvCheckpointStore::load_v1(const std::string& path,
                                            const KvCheckpointReaderIdentity& reader,
                                            const KvNumericalSettings& expected_numerical,
                                            const Sha256Digest& expected_prompt_sha256,
                                            const Sha256Digest& expected_namespace_sha256,
                                            std::uint32_t requested_schema_version,
                                            KvStateSnapshot* live_state,
                                            std::string* out_err) {
  if (requested_schema_version >= 2) {
    if (out_err) *out_err = "kv_ckpt_v2 multimodal schema is locked until #827 lands";
    return INKLING_ERR_V2_LOCKED_UNTIL_827;
  }
  if (live_state == nullptr || path.empty()) {
    if (out_err) *out_err = "load_v1: invalid arguments";
    return INKLING_ERR_INVALID_ARG;
  }
  if (!reader.identity_known || is_all_zero(reader.pack_sha256)) {
    if (out_err) {
      *out_err = "reader with unknown/unverified pack identity must decline stamped checkpoint";
    }
    return INKLING_ERR_UNKNOWN_READER_IDENTITY;
  }

  // Open ONCE and validate header, identity, and payload from the exact same fd before mutating live_state.
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (out_err) *out_err = std::string("open checkpoint failed: ") + std::strerror(errno);
    return INKLING_ERR_IO;
  }

  auto close_fd = [&]() { ::close(fd); };

  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    if (out_err) *out_err = "checkpoint is not a regular file";
    close_fd();
    return INKLING_ERR_CKPT_CORRUPT;
  }

  DiskHeaderV1 hdr{};
  if (!read_exact_fd(fd, &hdr, sizeof(hdr), out_err)) {
    close_fd();
    return INKLING_ERR_CKPT_CORRUPT;
  }
  if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
    if (out_err) *out_err = "invalid checkpoint magic";
    close_fd();
    return INKLING_ERR_CKPT_CORRUPT;
  }
  if (hdr.schema_version == 2) {
    if (out_err) *out_err = "kv_ckpt_v2 checkpoint locked until #827 lands";
    close_fd();
    return INKLING_ERR_V2_LOCKED_UNTIL_827;
  }
  if (hdr.schema_version != 1 || (hdr.flags & ~kKnownFlags) != 0) {
    if (out_err) *out_err = "unsupported checkpoint schema version or unknown flags";
    close_fd();
    return INKLING_ERR_CKPT_CORRUPT;
  }
  if ((hdr.flags & kFlagHasMedia) != 0) {
    if (out_err) *out_err = "kv_ckpt_v1 rejects media checkpoints through #827";
    close_fd();
    return INKLING_ERR_MEDIA_CKPT_REJECTED_V1;
  }

  Sha256Digest prod_sha{};
  std::memcpy(prod_sha.data(), hdr.producer_pack_sha256, 32);
  if (is_all_zero(prod_sha) || !constant_time_equal(prod_sha, reader.pack_sha256)) {
    if (out_err) *out_err = "producer/reader pack SHA-256 identity mismatch";
    close_fd();
    return INKLING_ERR_PACK_IDENTITY_MISMATCH;
  }
  if (hdr.backend_id != static_cast<std::uint32_t>(reader.backend_id) ||
      hdr.backend_layout_version != reader.backend_layout_version ||
      hdr.act_dtype != static_cast<std::uint32_t>(reader.act_dtype)) {
    if (out_err) *out_err = "backend id, layout version, or activation dtype mismatch";
    close_fd();
    return INKLING_ERR_PACK_IDENTITY_MISMATCH;
  }
  if (hdr.swa_type_k != static_cast<std::uint32_t>(reader.swa_type_k) ||
      hdr.swa_type_v != static_cast<std::uint32_t>(reader.swa_type_v) ||
      hdr.full_type_k != static_cast<std::uint32_t>(reader.full_type_k) ||
      hdr.full_type_v != static_cast<std::uint32_t>(reader.full_type_v)) {
    if (out_err) *out_err = "per-cache SWA/full K/V format mismatch";
    close_fd();
    return INKLING_ERR_CKPT_KV_FORMAT_MISMATCH;
  }
  if (hdr.max_ctx_at_save == 0 || hdr.max_ctx_at_save > reader.max_ctx_capacity) {
    if (out_err) *out_err = "saved max_ctx exceeds reader capacity";
    close_fd();
    return INKLING_ERR_CKPT_KV_FORMAT_MISMATCH;
  }

  KvNumericalSettings hdr_num{};
  hdr_num.rms_norm_eps = hdr.rms_norm_eps;
  hdr_num.log_scaling_n_floor = hdr.log_scaling_n_floor;
  hdr_num.log_scaling_alpha = hdr.log_scaling_alpha;
  hdr_num.final_logit_softcapping = hdr.final_logit_softcapping;
  hdr_num.loop_core_start = hdr.loop_core_start;
  hdr_num.loop_core_end = hdr.loop_core_end;
  hdr_num.loop_num_passes = hdr.loop_num_passes;
  hdr_num.attn_res_block_size = hdr.attn_res_block_size;
  hdr_num.sconv_kernel_size = hdr.sconv_kernel_size;
  if (!(hdr_num == expected_numerical)) {
    if (out_err) *out_err = "numerical settings mismatch";
    close_fd();
    return INKLING_ERR_CKPT_NUMERICAL_MISMATCH;
  }

  Sha256Digest file_prompt{};
  Sha256Digest file_ns{};
  std::memcpy(file_prompt.data(), hdr.prompt_sha256, 32);
  std::memcpy(file_ns.data(), hdr.namespace_sha256, 32);
  if (!constant_time_equal(file_prompt, expected_prompt_sha256) ||
      !constant_time_equal(file_ns, expected_namespace_sha256)) {
    if (out_err) *out_err = "prompt or namespace SHA-256 mismatch";
    close_fd();
    return INKLING_ERR_CKPT_CORRUPT;
  }

  // Validate exact payload size against st_size before allocating staging vectors.
  const std::uint64_t b_swa_pos = hdr.swa_positions_count * sizeof(std::int32_t);
  const std::uint64_t b_swa_kv = hdr.swa_kv_bytes_count;
  const std::uint64_t b_full_pos = hdr.full_positions_count * sizeof(std::int32_t);
  const std::uint64_t b_full_kv = hdr.full_kv_bytes_count;
  const std::uint64_t b_conv = hdr.loop_conv_state_bytes_count;
  const std::uint64_t b_logits = hdr.boundary_logits_count * sizeof(float);
  const std::uint64_t total_payload =
      b_swa_pos + b_swa_kv + b_full_pos + b_full_kv + b_conv + b_logits;

  if (static_cast<std::uint64_t>(st.st_size) != sizeof(DiskHeaderV1) + total_payload) {
    if (out_err) *out_err = "checkpoint file length mismatch (truncated or trailing bytes)";
    close_fd();
    return INKLING_ERR_CKPT_CORRUPT;
  }

  KvStateSnapshot staged;
  staged.has_media = false;
  staged.pos = hdr.pos;
  staged.prompt_sha256 = file_prompt;
  staged.namespace_sha256 = file_ns;
  staged.swa_positions.resize(static_cast<std::size_t>(hdr.swa_positions_count));
  staged.swa_kv_bytes.resize(static_cast<std::size_t>(hdr.swa_kv_bytes_count));
  staged.full_positions.resize(static_cast<std::size_t>(hdr.full_positions_count));
  staged.full_kv_bytes.resize(static_cast<std::size_t>(hdr.full_kv_bytes_count));
  staged.loop_conv_state_bytes.resize(static_cast<std::size_t>(hdr.loop_conv_state_bytes_count));
  staged.boundary_logits.resize(static_cast<std::size_t>(hdr.boundary_logits_count));

  if ((b_swa_pos > 0 && !read_exact_fd(fd, staged.swa_positions.data(), b_swa_pos, out_err)) ||
      (b_swa_kv > 0 && !read_exact_fd(fd, staged.swa_kv_bytes.data(), b_swa_kv, out_err)) ||
      (b_full_pos > 0 && !read_exact_fd(fd, staged.full_positions.data(), b_full_pos, out_err)) ||
      (b_full_kv > 0 && !read_exact_fd(fd, staged.full_kv_bytes.data(), b_full_kv, out_err)) ||
      (b_conv > 0 && !read_exact_fd(fd, staged.loop_conv_state_bytes.data(), b_conv, out_err)) ||
      (b_logits > 0 && !read_exact_fd(fd, staged.boundary_logits.data(), b_logits, out_err))) {
    close_fd();
    return INKLING_ERR_CKPT_CORRUPT;
  }
  close_fd();

  Sha256Hasher h;
  if (b_swa_pos > 0) h.update(staged.swa_positions.data(), b_swa_pos);
  if (b_swa_kv > 0) h.update(staged.swa_kv_bytes.data(), b_swa_kv);
  if (b_full_pos > 0) h.update(staged.full_positions.data(), b_full_pos);
  if (b_full_kv > 0) h.update(staged.full_kv_bytes.data(), b_full_kv);
  if (b_conv > 0) h.update(staged.loop_conv_state_bytes.data(), b_conv);
  if (b_logits > 0) h.update(staged.boundary_logits.data(), b_logits);
  const Sha256Digest got_payload_sha = h.finish();

  Sha256Digest exp_payload_sha{};
  std::memcpy(exp_payload_sha.data(), hdr.payload_sha256, 32);
  if (!constant_time_equal(got_payload_sha, exp_payload_sha)) {
    if (out_err) *out_err = "checkpoint payload SHA-256 mismatch";
    return INKLING_ERR_CKPT_CORRUPT;
  }

  *live_state = std::move(staged);
  return INKLING_OK;
}

namespace {

void hash_u32_le(Sha256Hasher& hasher, std::uint32_t v) noexcept {
  const std::uint8_t b[4] = {
      static_cast<std::uint8_t>(v & 0xffu),
      static_cast<std::uint8_t>((v >> 8u) & 0xffu),
      static_cast<std::uint8_t>((v >> 16u) & 0xffu),
      static_cast<std::uint8_t>((v >> 24u) & 0xffu),
  };
  hasher.update(b, sizeof(b));
}

void hash_u64_le(Sha256Hasher& hasher, std::uint64_t v) noexcept {
  const std::uint8_t b[8] = {
      static_cast<std::uint8_t>(v & 0xffu),
      static_cast<std::uint8_t>((v >> 8u) & 0xffu),
      static_cast<std::uint8_t>((v >> 16u) & 0xffu),
      static_cast<std::uint8_t>((v >> 24u) & 0xffu),
      static_cast<std::uint8_t>((v >> 32u) & 0xffu),
      static_cast<std::uint8_t>((v >> 40u) & 0xffu),
      static_cast<std::uint8_t>((v >> 48u) & 0xffu),
      static_cast<std::uint8_t>((v >> 56u) & 0xffu),
  };
  hasher.update(b, sizeof(b));
}

}  // namespace

Sha256Digest hash_committed_tokens_v1(const std::vector<std::int32_t>& committed_tokens,
                                      std::uint32_t cursor_pos) {
  static constexpr char kDomain[] = "inkling.kv_ckpt.v1.committed_tokens";
  Sha256Hasher hasher;
  hasher.update(kDomain, sizeof(kDomain));
  hash_u64_le(hasher, static_cast<std::uint64_t>(committed_tokens.size()));
  hash_u32_le(hasher, cursor_pos);
  for (std::int32_t tok : committed_tokens) {
    hash_u32_le(hasher, static_cast<std::uint32_t>(tok));
  }
  return hasher.finish();
}

Sha256Digest hash_namespace_template_v1(const std::string& session_namespace,
                                        const std::string& chat_template_id) {
  static constexpr char kDomain[] = "inkling.kv_ckpt.v1.namespace_template";
  Sha256Hasher hasher;
  hasher.update(kDomain, sizeof(kDomain));
  hash_u64_le(hasher, static_cast<std::uint64_t>(session_namespace.size()));
  if (!session_namespace.empty()) {
    hasher.update(session_namespace.data(), session_namespace.size());
  }
  hash_u64_le(hasher, static_cast<std::uint64_t>(chat_template_id.size()));
  if (!chat_template_id.empty()) {
    hasher.update(chat_template_id.data(), chat_template_id.size());
  }
  return hasher.finish();
}

inkling_status_t validate_boundary_logits_v1(const std::vector<float>& loaded_logits,
                                             const std::vector<float>& expected_logits,
                                             std::size_t expected_vocab_size,
                                             double max_abs_tol,
                                             std::int32_t* out_selected_token,
                                             double* out_max_abs_diff,
                                             std::string* out_err) {
  if (expected_vocab_size == 0 || max_abs_tol < 0.0) {
    if (out_err) *out_err = "validate_boundary_logits_v1: invalid vocab size or tolerance";
    return INKLING_ERR_INVALID_ARG;
  }
  if (loaded_logits.size() != expected_vocab_size) {
    if (out_err) {
      *out_err = "boundary_logits size mismatch (" + std::to_string(loaded_logits.size()) +
                 " vs expected full vocab " + std::to_string(expected_vocab_size) + ")";
    }
    return INKLING_ERR_CKPT_CORRUPT;
  }
  if (!expected_logits.empty() && expected_logits.size() != expected_vocab_size) {
    if (out_err) {
      *out_err = "expected boundary_logits size mismatch (" +
                 std::to_string(expected_logits.size()) + " vs " +
                 std::to_string(expected_vocab_size) + ")";
    }
    return INKLING_ERR_INVALID_ARG;
  }

  std::int32_t best_id = -1;
  float best_val = 0.0f;
  double max_diff = 0.0;
  for (std::size_t i = 0; i < expected_vocab_size; ++i) {
    const float v = loaded_logits[i];
    if (!std::isfinite(v)) {
      if (out_err) *out_err = "loaded boundary_logits contains non-finite value";
      return INKLING_ERR_CKPT_CORRUPT;
    }
    if (best_id < 0 || v > best_val) {
      best_val = v;
      best_id = static_cast<std::int32_t>(i);
    }
    if (!expected_logits.empty()) {
      const float e = expected_logits[i];
      if (!std::isfinite(e)) {
        if (out_err) *out_err = "expected boundary_logits contains non-finite value";
        return INKLING_ERR_CKPT_CORRUPT;
      }
      const double d = std::fabs(static_cast<double>(v) - static_cast<double>(e));
      if (d > max_diff) {
        max_diff = d;
      }
    }
  }
  if (out_selected_token) *out_selected_token = best_id;
  if (out_max_abs_diff) *out_max_abs_diff = max_diff;
  if (!expected_logits.empty() && max_diff > max_abs_tol) {
    if (out_err) {
      *out_err = "loaded boundary_logits max_abs_diff " + std::to_string(max_diff) +
                 " exceeded tolerance " + std::to_string(max_abs_tol);
    }
    return INKLING_ERR_CKPT_CORRUPT;
  }
  return INKLING_OK;
}

}  // namespace inkling
