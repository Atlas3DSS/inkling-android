#include "inkling/self_tests.h"

#include "inkling/kv_checkpoint.h"
#include "inkling/memory_budget.h"
#include "inkling/runtime_c.h"
#include "inkling/sha256.h"
#include "inkling/staging_ring.h"

#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace inkling::tests {
namespace {

namespace fs = std::filesystem;

constexpr std::uint64_t kMiB = 1024ull * 1024ull;

struct CheckCtx {
  SuiteResult res;
  void check(bool cond, const char* expr) {
    if (cond) {
      ++res.passed;
    } else {
      ++res.failed;
      if (!res.details.empty()) res.details += "; ";
      res.details += std::string("FAIL: ") + expr;
    }
  }
};

#define INKLING_CHK(ctx, expr) (ctx).check(static_cast<bool>(expr), #expr)

std::string json_esc(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    if (ch == '"' || ch == '\\') out.push_back('\\');
    if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\r') {
      out += "\\r";
    } else {
      out.push_back(ch);
    }
  }
  return out;
}

inkling_memory_budget_config_t make_budget_cfg(std::uint64_t staging_cap,
                                               std::uint64_t hard_cap,
                                               std::uint64_t headroom) {
  inkling_memory_budget_config_t c{};
  c.struct_size = sizeof(c);
  c.abi_version = INKLING_RUNTIME_ABI_VERSION;
  c.staging_ring_capacity_bytes = staging_cap;
  c.hard_process_budget_bytes = hard_cap;
  c.os_headroom_reserve_bytes = headroom;
  c.per_heap_reserve_bytes = 256ull * kMiB;
  c.allow_step_down = 0;
  return c;
}

inkling_kv_layout_t make_kv_layout(inkling_kv_dtype_t swa_k, inkling_kv_dtype_t swa_v,
                                   inkling_kv_dtype_t full_k, inkling_kv_dtype_t full_v,
                                   std::uint32_t n_ctx, std::uint32_t n_ubatch,
                                   bool split_verified, bool quant_v_verified) {
  inkling_kv_layout_t l{};
  l.struct_size = sizeof(l);
  l.abi_version = INKLING_RUNTIME_ABI_VERSION;
  l.swa_type_k = swa_k;
  l.swa_type_v = swa_v;
  l.full_type_k = full_k;
  l.full_type_v = full_v;
  l.n_ctx = n_ctx;
  l.n_swa_window = 1024;
  l.n_ubatch = n_ubatch;
  l.separate_swa_full_kv_verified = split_verified ? 1 : 0;
  l.bias_aware_quant_v_verified = quant_v_verified ? 1 : 0;
  return l;
}

class FakeRingMemoryOps : public IRingMemoryOps {
 public:
  FakeRingMemoryOps(std::uint32_t num_subbufs, std::size_t subbuf_bytes, bool host_coherent,
                    std::uint64_t atom_size, bool requires_bounce, std::uint32_t num_bounce,
                    std::size_t bounce_bytes)
      : host_coherent_(host_coherent),
        atom_size_(atom_size),
        requires_bounce_(requires_bounce),
        bounce_bytes_(bounce_bytes) {
    subbufs_.assign(num_subbufs, std::vector<std::uint8_t>(subbuf_bytes, 0));
    if (requires_bounce_) {
      bounces_.assign(num_bounce, std::vector<std::uint8_t>(bounce_bytes, 0));
    }
  }

  bool is_host_coherent() const noexcept override { return host_coherent_; }
  std::uint64_t non_coherent_atom_size() const noexcept override { return atom_size_; }

  std::uint8_t* mapped_ptr(std::uint32_t subbuf_idx, std::uint64_t offset) noexcept override {
    if (requires_bounce_ || subbuf_idx >= subbufs_.size() ||
        offset >= subbufs_[subbuf_idx].size()) {
      return nullptr;
    }
    return subbufs_[subbuf_idx].data() + offset;
  }

  bool requires_bounce_buffer() const noexcept override { return requires_bounce_; }
  std::uint8_t* bounce_ptr(std::uint32_t bounce_idx) noexcept override {
    if (!requires_bounce_ || bounce_idx >= bounces_.size()) return nullptr;
    return bounces_[bounce_idx].data();
  }
  std::uint64_t bounce_buffer_bytes() const noexcept override { return bounce_bytes_; }

  bool flush_non_coherent_range(std::uint32_t subbuf_idx, std::uint64_t aligned_offset,
                                std::uint64_t aligned_length) override {
    if (subbuf_idx >= subbufs_.size()) return false;
    if ((aligned_offset % atom_size_) != 0 || (aligned_length % atom_size_) != 0) return false;
    std::lock_guard<std::mutex> g(mu_);
    flushes_.push_back({subbuf_idx, aligned_offset, aligned_length});
    return true;
  }

  bool invalidate_non_coherent_range(std::uint32_t subbuf_idx, std::uint64_t aligned_offset,
                                     std::uint64_t aligned_length) override {
    if (subbuf_idx >= subbufs_.size()) return false;
    return (aligned_offset % atom_size_) == 0 && (aligned_length % atom_size_) == 0;
  }

  bool copy_bounce_to_device(std::uint32_t bounce_idx, std::uint32_t subbuf_idx,
                             std::uint64_t dst_offset, std::uint64_t len,
                             std::uint64_t* out_transfer_timeline_val) override {
    if (bounce_idx >= bounces_.size() || subbuf_idx >= subbufs_.size() ||
        dst_offset + len > subbufs_[subbuf_idx].size()) {
      return false;
    }
    std::memcpy(subbufs_[subbuf_idx].data() + dst_offset, bounces_[bounce_idx].data(), len);
    std::lock_guard<std::mutex> g(mu_);
    next_xfer_val_ += 1;
    if (out_transfer_timeline_val) *out_transfer_timeline_val = next_xfer_val_;
    return true;
  }

  struct FlushRec {
    std::uint32_t subbuf;
    std::uint64_t off;
    std::uint64_t len;
  };
  std::vector<FlushRec> flushes() const {
    std::lock_guard<std::mutex> g(mu_);
    return flushes_;
  }
  const std::vector<std::uint8_t>& subbuf(std::uint32_t i) const { return subbufs_.at(i); }

 private:
  bool host_coherent_;
  std::uint64_t atom_size_;
  bool requires_bounce_;
  std::size_t bounce_bytes_;
  std::vector<std::vector<std::uint8_t>> subbufs_;
  std::vector<std::vector<std::uint8_t>> bounces_;
  mutable std::mutex mu_;
  std::vector<FlushRec> flushes_;
  std::uint64_t next_xfer_val_ = 0;
};

class FakeRingSyncOps : public IRingSyncOps {
 public:
  std::uint64_t query_compute_timeline_completed() const noexcept override {
    return compute_completed.load(std::memory_order_acquire);
  }
  std::uint64_t query_transfer_timeline_completed() const noexcept override {
    return transfer_completed.load(std::memory_order_acquire);
  }
  std::atomic<std::uint64_t> compute_completed{0};
  std::atomic<std::uint64_t> transfer_completed{0};
};

class BlockingIoInterceptor : public IRingIoInterceptor {
 public:
  bool before_pread(std::uint32_t, std::uint64_t,
                    const std::atomic<bool>& cancel_flag) override {
    std::unique_lock<std::mutex> lk(mu_);
    entered_count_ += 1;
    cv_.notify_all();
    cv_.wait(lk, [&]() { return release_ || cancel_flag.load(std::memory_order_acquire); });
    return !cancel_flag.load(std::memory_order_acquire);
  }

  void on_cancel(std::uint32_t) noexcept override {
    std::lock_guard<std::mutex> g(mu_);
    cv_.notify_all();
  }

  void wait_until_entered(int expected) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&]() { return entered_count_ >= expected; });
  }
  void release_all() {
    {
      std::lock_guard<std::mutex> g(mu_);
      release_ = true;
    }
    cv_.notify_all();
  }
  void reset() {
    std::lock_guard<std::mutex> g(mu_);
    release_ = false;
    entered_count_ = 0;
  }

 private:
  std::mutex mu_;
  std::condition_variable cv_;
  bool release_ = false;
  int entered_count_ = 0;
};

bool write_test_file(const std::string& path, const std::vector<std::uint8_t>& data) {
  const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (fd < 0) return false;
  std::size_t off = 0;
  while (off < data.size()) {
    const ssize_t n = ::write(fd, data.data() + off, data.size() - off);
    if (n <= 0) {
      ::close(fd);
      return false;
    }
    off += static_cast<std::size_t>(n);
  }
  ::close(fd);
  return true;
}

}  // namespace

SuiteResult run_memory_budget_suite() {
  CheckCtx ctx;
  ctx.res.suite_name = "memory_budget";

  // 1. Separate staging cap vs deduplicated whole-process + OS headroom.
  {
    const auto cfg = make_budget_cfg(2560ull * kMiB, 6144ull * kMiB, 1024ull * kMiB);
    const auto kv =
        make_kv_layout(INKLING_KV_F16, INKLING_KV_F16, INKLING_KV_F16, INKLING_KV_F16, 16384, 64,
                       false, false);
    MemoryBudgetGovernor gov(cfg, kv);
    LiveGraphFootprint lg{48ull * kMiB, 24ull * kMiB, 192ull * kMiB, 40ull * kMiB, 96ull * kMiB};
    gov.set_live_graph(lg);

    AppManagedAccounting acct{};
    acct.resident_weights_bytes = 1349ull * kMiB;
    acct.kv_swa_bytes = 160ull * kMiB;
    acct.kv_full_bytes = 512ull * kMiB;
    acct.conv_state_bytes = 4ull * kMiB;
    acct.live_graph_peak_bytes = lg.total_bytes();
    acct.staging_ring_bytes = 2304ull * kMiB;
    acct.io_bounce_inflight_bytes = 64ull * kMiB;
    acct.vulkan_driver_overhead_bytes = 128ull * kMiB;
    acct.native_art_cost_bytes = 128ull * kMiB;
    gov.set_app_managed(acct);

    const auto d0 = gov.recheck_admission(AdmissionTrigger::InitialLoad);
    INKLING_CHK(ctx, d0.admitted && d0.status == INKLING_OK);

    // Staging cap exceeded even though total + headroom <= 6 GiB.
    acct.staging_ring_bytes = 2560ull * kMiB + 1;
    acct.resident_weights_bytes = 1000ull * kMiB;
    gov.set_app_managed(acct);
    const auto d_staging = gov.recheck_admission(AdmissionTrigger::InitialLoad);
    INKLING_CHK(ctx, !d_staging.admitted && d_staging.status == INKLING_ERR_BUDGET_EXCEEDED);

    // Under staging cap, whole-process + OS headroom exceeded.
    acct.staging_ring_bytes = 2560ull * kMiB;
    acct.resident_weights_bytes = 1600ull * kMiB;
    gov.set_app_managed(acct);
    const auto d_proc = gov.recheck_admission(AdmissionTrigger::ContextGrowth);
    INKLING_CHK(ctx, !d_proc.admitted && d_proc.status == INKLING_ERR_BUDGET_EXCEEDED);

    // Context growth 16K -> 64K F16 (+1536 MiB full KV) rejected, vision load/unload toggles cleanly.
    acct.resident_weights_bytes = 1100ull * kMiB;
    acct.staging_ring_bytes = 2000ull * kMiB;
    acct.vision_transient_bytes = 850ull * kMiB;
    gov.set_app_managed(acct);
    INKLING_CHK(ctx, !gov.recheck_admission(AdmissionTrigger::VisionLoad).admitted);
    acct.vision_transient_bytes = 0;
    gov.set_app_managed(acct);
    INKLING_CHK(ctx, gov.recheck_admission(AdmissionTrigger::VisionUnload).admitted);

    // TrimMemory reduces hard cap -> must reject.
    gov.set_hard_process_budget(4096ull * kMiB);
    INKLING_CHK(ctx, !gov.recheck_admission(AdmissionTrigger::TrimMemory).admitted);

    // Understated live_graph_peak_bytes rejected.
    acct.live_graph_peak_bytes = lg.total_bytes() - 1;
    gov.set_app_managed(acct);
    INKLING_CHK(ctx,
                gov.recheck_admission(AdmissionTrigger::InitialLoad).status == INKLING_ERR_INVALID_ARG);
  }

  // 2. d7cb78c KV gate: reject distinct SWA/full or quantized V unless verified flags are set.
  {
    const auto cfg = make_budget_cfg(2048ull * kMiB, 8192ull * kMiB, 1024ull * kMiB);
    const auto bad_split =
        make_kv_layout(INKLING_KV_F16, INKLING_KV_F16, INKLING_KV_Q8_0, INKLING_KV_F16, 16384, 64,
                       false, true);
    MemoryBudgetGovernor g1(cfg, bad_split);
    INKLING_CHK(ctx,
                g1.recheck_admission(AdmissionTrigger::InitialLoad).status ==
                    INKLING_ERR_UNSUPPORTED_KV_COMBO);

    const auto bad_qv =
        make_kv_layout(INKLING_KV_F16, INKLING_KV_F16, INKLING_KV_Q4_0, INKLING_KV_Q4_0, 16384, 64,
                       true, false);
    MemoryBudgetGovernor g2(cfg, bad_qv);
    INKLING_CHK(ctx,
                g2.recheck_admission(AdmissionTrigger::InitialLoad).status ==
                    INKLING_ERR_UNSUPPORTED_KV_COMBO);

    const auto ok_qv =
        make_kv_layout(INKLING_KV_F16, INKLING_KV_F16, INKLING_KV_Q4_0, INKLING_KV_Q4_0, 16384, 64,
                       true, true);
    MemoryBudgetGovernor g3(cfg, ok_qv);
    INKLING_CHK(ctx, g3.recheck_admission(AdmissionTrigger::InitialLoad).admitted);
  }

  // 3. Per-heap VK_EXT_memory_budget dynamic checking + absent-extension fallback.
  {
    PerHeapBudgetGovernor heap_gov(512ull * kMiB);
    VulkanHeapSnapshot snap{};
    snap.heap_count = 2;
    snap.budget_ext_present = true;
    snap.static_heap_size[0] = 8192ull * kMiB;
    snap.heap_budget[0] = 4096ull * kMiB;
    snap.heap_usage[0] = 3000ull * kMiB;
    snap.static_heap_size[1] = 4096ull * kMiB;
    snap.heap_budget[1] = 2048ull * kMiB;
    snap.heap_usage[1] = 500ull * kMiB;

    // Remaining on heap 0 = 4096 - 3000 - 512 = 584 MiB.
    INKLING_CHK(ctx, heap_gov.try_allocate(0, 500ull * kMiB, snap) == INKLING_OK);
    // Simulate changing OS pressure lowering heapBudget[0] to 3400 and raising usage.
    snap.heap_usage[0] = 3350ull * kMiB;
    snap.heap_budget[0] = 3400ull * kMiB;
    INKLING_CHK(ctx,
                heap_gov.try_allocate(0, 100ull * kMiB, snap) == INKLING_ERR_HEAP_BUDGET_EXCEEDED);
    // Independent heap 1 still has room.
    INKLING_CHK(ctx, heap_gov.try_allocate(1, 512ull * kMiB, snap) == INKLING_OK);

    // Fallback when VK_EXT_memory_budget is absent.
    PerHeapBudgetGovernor fb_gov(512ull * kMiB);
    VulkanHeapSnapshot fb{};
    fb.heap_count = 1;
    fb.budget_ext_present = false;
    fb.static_heap_size[0] = 8192ull * kMiB;
    fb.sys_mem_available_bytes = 3072ull * kMiB;
    INKLING_CHK(ctx, fb_gov.try_allocate(0, 2048ull * kMiB, fb) == INKLING_OK);
    INKLING_CHK(ctx,
                fb_gov.try_allocate(0, 600ull * kMiB, fb) == INKLING_ERR_HEAP_BUDGET_EXCEEDED);
    fb_gov.record_free(0, 1024ull * kMiB);
    INKLING_CHK(ctx, fb_gov.try_allocate(0, 600ull * kMiB, fb) == INKLING_OK);
  }

  // 4. Observed Linux proc counters stay independent of app-managed allocator totals.
  {
    const ObservedMemorySnapshot obs = read_linux_proc_observed();
    INKLING_CHK(ctx, obs.vm_rss_bytes > 0);
    INKLING_CHK(ctx, obs.mem_total_bytes > 0);
  }

  // 5. Committed KV length vs emitted length accounting (including one-output regression).
  {
    // n_predict=1 evaluates only the prompt and samples 1 token without feeding it back to decode.
    INKLING_CHK(ctx, committed_decode_tokens_for_emitted(1u) == 0u);
    const ContextLengthAccounting one_out =
        compute_context_length_accounting(260u, committed_decode_tokens_for_emitted(1u), 1u);
    INKLING_CHK(ctx, one_out.decode_tokens_fed == 0u);
    INKLING_CHK(ctx, one_out.emitted_tokens == 1u);
    INKLING_CHK(ctx, one_out.committed_kv_tokens == 260u);
    INKLING_CHK(ctx, one_out.total_sequence_length_including_final_emitted == 261u);

    // n_predict=0 feeds and emits 0 decode tokens.
    INKLING_CHK(ctx, committed_decode_tokens_for_emitted(0u) == 0u);
    const ContextLengthAccounting zero_out =
        compute_context_length_accounting(44u, committed_decode_tokens_for_emitted(0u), 0u);
    INKLING_CHK(ctx, zero_out.committed_kv_tokens == 44u);
    INKLING_CHK(ctx, zero_out.total_sequence_length_including_final_emitted == 44u);

    // Multi-step decode feeds (emitted - 1) tokens: final emitted token is not fed into KV.
    const ContextLengthAccounting gal_4k =
        compute_context_length_accounting(260u, committed_decode_tokens_for_emitted(8u), 8u);
    INKLING_CHK(ctx, gal_4k.decode_tokens_fed == 7u);
    INKLING_CHK(ctx, gal_4k.committed_kv_tokens == 267u);
    INKLING_CHK(ctx, gal_4k.total_sequence_length_including_final_emitted == 268u);

    const ContextLengthAccounting gal_8k_16k =
        compute_context_length_accounting(128u, committed_decode_tokens_for_emitted(8u), 8u);
    INKLING_CHK(ctx, gal_8k_16k.committed_kv_tokens == 135u);
    INKLING_CHK(ctx, gal_8k_16k.total_sequence_length_including_final_emitted == 136u);

    INKLING_CHK(ctx, compute_context_length_accounting(
                         3840u, committed_decode_tokens_for_emitted(4u), 4u)
                         .committed_kv_tokens == 3843u);
    INKLING_CHK(ctx, compute_context_length_accounting(
                         7680u, committed_decode_tokens_for_emitted(4u), 4u)
                         .committed_kv_tokens == 7683u);
    INKLING_CHK(ctx, compute_context_length_accounting(
                         15360u, committed_decode_tokens_for_emitted(4u), 4u)
                         .committed_kv_tokens == 15363u);
  }

  return ctx.res;
}

SuiteResult run_staging_ring_suite(const std::string& work_dir) {
  CheckCtx ctx;
  ctx.res.suite_name = "staging_ring";

  const fs::path dir = fs::path(work_dir) / ("ring_test_" + std::to_string(::getpid()));
  fs::create_directories(dir);

  const std::size_t pack_size = 256u * 1024u;
  std::vector<std::uint8_t> data_a(pack_size);
  std::vector<std::uint8_t> data_b(pack_size);
  for (std::size_t i = 0; i < pack_size; ++i) {
    data_a[i] = static_cast<std::uint8_t>((i * 7u + 3u) & 0xffu);
    data_b[i] = static_cast<std::uint8_t>((i * 13u + 91u) & 0xffu);
  }
  const std::string path_a = (dir / "pack_a.bin").string();
  const std::string path_b = (dir / "pack_b.bin").string();
  const std::string path_chunk = (dir / "pack_chunked.bin").string();
  INKLING_CHK(ctx, write_test_file(path_a, data_a));
  INKLING_CHK(ctx, write_test_file(path_b, data_b));

  // 1. Full 256-bit opened-fd identity survives path-swap TOCTOU rename.
  std::shared_ptr<PackHandle> handle_a;
  std::string err;
  INKLING_CHK(ctx, PackHandle::open_verified_file(path_a, &handle_a, &err));
  INKLING_CHK(ctx, constant_time_equal(handle_a->pack_sha256(),
                                       sha256_bytes(data_a.data(), data_a.size())));
  INKLING_CHK(ctx, handle_a->pack_revision_hint() == digest_lookup_hint_u64(handle_a->pack_sha256()));

  // Swap path_a on disk via rename with data_b; opened immutable fd MUST still serve data_a.
  const std::string path_a_swap = (dir / "pack_a_swap.bin").string();
  INKLING_CHK(ctx, write_test_file(path_a_swap, data_b));
  fs::rename(path_a_swap, path_a);
  std::vector<std::uint8_t> read_back(4096);
  std::uint64_t log_bytes = 0;
  INKLING_CHK(ctx, handle_a->read_verified_range(8192, 4096, read_back.data(), &log_bytes, &err));
  INKLING_CHK(ctx, std::memcmp(read_back.data(), data_a.data() + 8192, 4096) == 0);

  // 2. Chunk manifest verification + tamper detection.
  INKLING_CHK(ctx, write_test_file(path_chunk, data_a));
  std::vector<ChunkManifestEntry> chunks;
  for (std::size_t off = 0; off < pack_size; off += 65536u) {
    chunks.push_back(ChunkManifestEntry{
        off, 65536u, sha256_bytes(data_a.data() + off, 65536u)});
  }
  std::shared_ptr<PackHandle> chunk_handle;
  INKLING_CHK(ctx, PackHandle::open_chunk_manifest(path_chunk, handle_a->pack_sha256(), chunks,
                                                   &chunk_handle, &err));
  std::vector<std::uint8_t> cross_span(8192);
  INKLING_CHK(ctx, chunk_handle->read_verified_range(65536u - 4096u, 8192u, cross_span.data(),
                                                     &log_bytes, &err));
  INKLING_CHK(ctx, log_bytes == 131072u);
  INKLING_CHK(ctx, std::memcmp(cross_span.data(), data_a.data() + 65536u - 4096u, 8192u) == 0);

  // Tamper 1 byte in chunk 1 -> must fail on read.
  {
    const int tfd = ::open(path_chunk.c_str(), O_RDWR);
    const std::uint8_t bad = static_cast<std::uint8_t>(data_a[70000] ^ 0xffu);
    INKLING_CHK(ctx, ::pwrite(tfd, &bad, 1, 70000) == 1);
    ::close(tfd);
  }
  INKLING_CHK(ctx, !chunk_handle->read_verified_range(65536u, 1024u, cross_span.data(),
                                                      &log_bytes, &err));

  // Restore path_a to data_a for ring tests.
  INKLING_CHK(ctx, write_test_file(path_a, data_a));
  handle_a.reset();
  std::shared_ptr<PackHandle> pack_a, pack_b;
  INKLING_CHK(ctx, PackHandle::open_verified_file(path_a, &pack_a, &err));
  INKLING_CHK(ctx, PackHandle::open_verified_file(path_b, &pack_b, &err));

  // 3. Delayed I/O, active GPU reads, cancel-and-join, pack switch, nonCoherentAtomSize.
  {
    FakeRingMemoryOps mem_ops(1, 4u * 65536u, /*host_coherent=*/false, /*atom_size=*/64,
                              /*requires_bounce=*/false, 0, 0);
    FakeRingSyncOps sync_ops;
    BlockingIoInterceptor interceptor;
    StagingRingConfig rcfg{4, 1024, 4u * 65536u, 0, 0};
    StagingRingController ring(rcfg, pack_a, &mem_ops, &sync_ops, nullptr, &interceptor);
    INKLING_CHK(ctx, ring.validate_layout_and_budget(&err) == INKLING_OK);

    // Delayed I/O: slot 0 blocked before pread -> cannot recycle without cancel-and-join.
    INKLING_CHK(ctx, ring.begin_load(0, pack_a, 6, 0, 1, 0, 300, 1, &err) == INKLING_OK);
    interceptor.wait_until_entered(1);
    INKLING_CHK(ctx, !ring.can_recycle_slot(0, &err));
    INKLING_CHK(ctx, ring.recycle_slot(0, false, &err) == INKLING_ERR_SLOT_BUSY);

    // Cancel-and-join: aborts delayed I/O worker cleanly before touching slot memory.
    INKLING_CHK(ctx, ring.recycle_slot(0, true, &err) == INKLING_OK);
    const RingSlot s0_after_cancel = ring.slot_snapshot(0);
    INKLING_CHK(ctx, s0_after_cancel.state == SlotState::Free && s0_after_cancel.generation == 3);

    // Now release interceptor for normal load on slot 0.
    interceptor.reset();
    interceptor.release_all();
    INKLING_CHK(ctx, ring.begin_load(0, pack_a, 6, 0, 1, 1024, 300, 2, &err) == INKLING_OK);
    INKLING_CHK(ctx, ring.wait_io_complete(0, &err) == INKLING_OK);
    const RingSlot s0_loaded = ring.slot_snapshot(0);
    INKLING_CHK(ctx, s0_loaded.state == SlotState::Ready);
    INKLING_CHK(ctx, s0_loaded.aligned_length == 320);  // 300 rounded up to 64-byte atom
    INKLING_CHK(ctx, ring.total_non_coherent_flushes() == 1);
    INKLING_CHK(ctx, std::memcmp(mem_ops.subbuf(0).data() + s0_loaded.byte_offset,
                                 data_a.data() + 1024, 300) == 0);

    // GPU compute in flight blocks recycle & pack switch until timeline reaches value.
    INKLING_CHK(ctx,
                ring.mark_in_flight_gpu(0, s0_loaded.generation, 10, &err) == INKLING_OK);
    INKLING_CHK(ctx, !ring.can_recycle_slot(0, &err));
    INKLING_CHK(ctx, ring.recycle_slot(0, true, &err) == INKLING_ERR_SLOT_BUSY);
    INKLING_CHK(ctx, ring.switch_pack(pack_b, &err) == INKLING_ERR_SLOT_BUSY);

    // Loading a different pack before switch_pack must fail.
    INKLING_CHK(ctx,
                ring.begin_load(1, pack_b, 0, 0, 1, 0, 300, 3, &err) ==
                    INKLING_ERR_PACK_IDENTITY_MISMATCH);

    sync_ops.compute_completed.store(10, std::memory_order_release);
    INKLING_CHK(ctx, ring.can_recycle_slot(0, &err));
    INKLING_CHK(ctx, ring.switch_pack(pack_b, &err) == INKLING_OK);

    // Load pack_b into slot 0 and verify exact new bytes.
    INKLING_CHK(ctx, ring.begin_load(0, pack_b, 7, 2, 3, 2048, 512, 4, &err) == INKLING_OK);
    INKLING_CHK(ctx, ring.wait_io_complete(0, &err) == INKLING_OK);
    const RingSlot s0_b = ring.slot_snapshot(0);
    INKLING_CHK(ctx, constant_time_equal(s0_b.pack_sha256, pack_b->pack_sha256()));
    INKLING_CHK(ctx, std::memcmp(mem_ops.subbuf(0).data() + s0_b.byte_offset,
                                 data_b.data() + 2048, 512) == 0);
  }

  // 4. Charged bounce buffers + transfer timeline gate + alignment validation.
  {
    FakeRingMemoryOps bounce_mem(1, 16384, false, 64, /*requires_bounce=*/true, 2, 4096);
    FakeRingSyncOps sync_ops;
    const auto cfg = make_budget_cfg(8192, 12288, 2048);
    const auto kv =
        make_kv_layout(INKLING_KV_F16, INKLING_KV_F16, INKLING_KV_F16, INKLING_KV_F16, 4096, 32,
                       false, false);
    MemoryBudgetGovernor gov(cfg, kv);
    AppManagedAccounting acct{};
    acct.resident_weights_bytes = 4096;  // + 4096 ring + 8192 bounce + 2048 headroom > 12288
    gov.set_app_managed(acct);

    StagingRingConfig rcfg{4, 1024, 16384, 2, 4096};
    StagingRingController ring_over(rcfg, pack_a, &bounce_mem, &sync_ops, &gov);
    INKLING_CHK(ctx, ring_over.validate_layout_and_budget(&err) == INKLING_ERR_BUDGET_EXCEEDED);

    gov.set_hard_process_budget(32768);
    StagingRingController ring_ok(rcfg, pack_a, &bounce_mem, &sync_ops, &gov);
    INKLING_CHK(ctx, ring_ok.validate_layout_and_budget(&err) == INKLING_OK);
    INKLING_CHK(ctx, ring_ok.begin_load(0, pack_a, 1, 0, 1, 512, 1024, 1, &err) == INKLING_OK);
    INKLING_CHK(ctx, ring_ok.wait_io_complete(0, &err) == INKLING_OK);
    INKLING_CHK(ctx, ring_ok.total_bounce_transfers() == 1);
    // Transfer timeline val is 1, completed is still 0 -> cannot recycle yet!
    INKLING_CHK(ctx, !ring_ok.can_recycle_slot(0, &err));
    INKLING_CHK(ctx, ring_ok.recycle_slot(0, false, &err) == INKLING_ERR_SLOT_BUSY);
    sync_ops.transfer_completed.store(1, std::memory_order_release);
    INKLING_CHK(ctx, ring_ok.can_recycle_slot(0, &err));
    INKLING_CHK(ctx, ring_ok.recycle_slot(0, false, &err) == INKLING_OK);
    INKLING_CHK(ctx, std::memcmp(bounce_mem.subbuf(0).data(), data_a.data() + 512, 1024) == 0);
  }

  // 5. Unaligned non-coherent stride must fail layout validation.
  {
    FakeRingMemoryOps mem_ops(1, 4096, false, 64, false, 0, 0);
    FakeRingSyncOps sync_ops;
    StagingRingConfig bad_cfg{2, 650, 4096, 0, 0};
    StagingRingController ring_bad(bad_cfg, pack_a, &mem_ops, &sync_ops);
    INKLING_CHK(ctx, ring_bad.validate_layout_and_budget(&err) == INKLING_ERR_INVALID_ARG);
  }

  std::error_code ec;
  fs::remove_all(dir, ec);
  return ctx.res;
}

SuiteResult run_kv_checkpoint_suite(const std::string& work_dir) {
  CheckCtx ctx;
  ctx.res.suite_name = "kv_checkpoint";

  const fs::path dir = fs::path(work_dir) / ("kv_test_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string ckpt_path = (dir / "session_01.inkv").string();

  const Sha256Digest pack_sha = sha256_bytes("pack-v1-bytes", 13);
  const Sha256Digest other_sha = sha256_bytes("pack-v2-bytes", 13);
  const Sha256Digest prompt_sha = sha256_bytes("hello inkling", 13);
  const Sha256Digest ns_sha = sha256_bytes("chat-v1", 7);

  KvCheckpointProducerIdentity prod{};
  prod.pack_sha256 = pack_sha;
  prod.backend_id = INKLING_BACKEND_TRACK1_GGUF_VULKAN;
  prod.backend_layout_version = 1;
  prod.act_dtype = INKLING_ACT_F16;
  prod.swa_type_k = INKLING_KV_F16;
  prod.swa_type_v = INKLING_KV_F16;
  prod.full_type_k = INKLING_KV_F16;
  prod.full_type_v = INKLING_KV_F16;
  prod.max_ctx_at_save = 16384;

  KvCheckpointReaderIdentity reader{};
  reader.identity_known = true;
  reader.pack_sha256 = pack_sha;
  reader.backend_id = INKLING_BACKEND_TRACK1_GGUF_VULKAN;
  reader.backend_layout_version = 1;
  reader.act_dtype = INKLING_ACT_F16;
  reader.swa_type_k = INKLING_KV_F16;
  reader.swa_type_v = INKLING_KV_F16;
  reader.full_type_k = INKLING_KV_F16;
  reader.full_type_v = INKLING_KV_F16;
  reader.max_ctx_capacity = 16384;

  KvNumericalSettings num{};

  KvStateSnapshot snap{};
  snap.has_media = false;
  snap.pos = 420;
  snap.prompt_sha256 = prompt_sha;
  snap.namespace_sha256 = ns_sha;
  snap.swa_positions = {417, 418, 419};
  snap.swa_kv_bytes = {1, 2, 3, 4, 5, 6, 7, 8};
  snap.full_positions = {0, 100, 200, 419};
  snap.full_kv_bytes = {9, 10, 11, 12, 13, 14, 15, 16};
  snap.loop_conv_state_bytes = {0xaa, 0xbb, 0xcc, 0xdd};
  snap.boundary_logits = {1.25f, -3.5f, 0.0f, 12.75f};

  std::string err, tmp_used;

  // 1. Media checkpoints rejected in v1; v2 locked until #827.
  {
    KvStateSnapshot media_snap = snap;
    media_snap.has_media = true;
    INKLING_CHK(ctx, KvCheckpointStore::save_v1(ckpt_path, prod, num, media_snap, &err) ==
                         INKLING_ERR_MEDIA_CKPT_REJECTED_V1);
    INKLING_CHK(ctx, !fs::exists(ckpt_path));
  }

  // 2. Atomic save & exact round-trip load.
  INKLING_CHK(ctx, KvCheckpointStore::save_v1(ckpt_path, prod, num, snap, &err, &tmp_used) ==
                       INKLING_OK);
  INKLING_CHK(ctx, tmp_used.find(".tmp.") != std::string::npos);
  INKLING_CHK(ctx, !fs::exists(tmp_used));

  KvStateSnapshot loaded{};
  INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, reader, num, prompt_sha, ns_sha, 1,
                                              &loaded, &err) == INKLING_OK);
  INKLING_CHK(ctx, loaded == snap);

  INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, reader, num, prompt_sha, ns_sha, 2,
                                              &loaded, &err) == INKLING_ERR_V2_LOCKED_UNTIL_827);

  // 3. Unknown reader, pack mismatch, KV format mismatch, numerical mismatch, prompt mismatch.
  {
    KvStateSnapshot scratch{};
    auto r_unknown = reader;
    r_unknown.identity_known = false;
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, r_unknown, num, prompt_sha, ns_sha, 1,
                                                &scratch, &err) ==
                         INKLING_ERR_UNKNOWN_READER_IDENTITY);

    auto r_bad_pack = reader;
    r_bad_pack.pack_sha256 = other_sha;
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, r_bad_pack, num, prompt_sha, ns_sha, 1,
                                                &scratch, &err) ==
                         INKLING_ERR_PACK_IDENTITY_MISMATCH);

    auto r_bad_kv = reader;
    r_bad_kv.full_type_v = INKLING_KV_Q4_0;
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, r_bad_kv, num, prompt_sha, ns_sha, 1,
                                                &scratch, &err) ==
                         INKLING_ERR_CKPT_KV_FORMAT_MISMATCH);

    auto bad_num = num;
    bad_num.loop_num_passes = 5;
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, reader, bad_num, prompt_sha, ns_sha, 1,
                                                &scratch, &err) ==
                         INKLING_ERR_CKPT_NUMERICAL_MISMATCH);

    INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, reader, num, other_sha, ns_sha, 1,
                                                &scratch, &err) == INKLING_ERR_CKPT_CORRUPT);
  }

  // 4. Transactional rollback on corruption/truncation + atomic temp cleanup on failed save.
  {
    KvStateSnapshot sentinel{};
    sentinel.pos = 77;
    sentinel.boundary_logits = {42.0f};
    const KvStateSnapshot sentinel_orig = sentinel;

    std::string failed_tmp;
    INKLING_CHK(ctx, KvCheckpointStore::save_v1(ckpt_path, prod, num, snap, &err, &failed_tmp,
                                                128) == INKLING_ERR_IO);
    INKLING_CHK(ctx, !failed_tmp.empty() && !fs::exists(failed_tmp));
    // Original valid checkpoint must still load cleanly.
    KvStateSnapshot still_good{};
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, reader, num, prompt_sha, ns_sha, 1,
                                                &still_good, &err) == INKLING_OK);

    // Flip last payload byte -> must fail SHA-256 and leave sentinel untouched.
    const auto sz = fs::file_size(ckpt_path);
    {
      const int cfd = ::open(ckpt_path.c_str(), O_RDWR);
      std::uint8_t b = 0;
      INKLING_CHK(ctx, ::pread(cfd, &b, 1, static_cast<off_t>(sz - 1)) == 1);
      b ^= 0x55u;
      INKLING_CHK(ctx, ::pwrite(cfd, &b, 1, static_cast<off_t>(sz - 1)) == 1);
      ::close(cfd);
    }
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, reader, num, prompt_sha, ns_sha, 1,
                                                &sentinel, &err) == INKLING_ERR_CKPT_CORRUPT);
    INKLING_CHK(ctx, sentinel == sentinel_orig);

    // Truncate by 1 byte -> must fail and leave sentinel untouched.
    fs::resize_file(ckpt_path, sz - 1);
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(ckpt_path, reader, num, prompt_sha, ns_sha, 1,
                                                &sentinel, &err) == INKLING_ERR_CKPT_CORRUPT);
    INKLING_CHK(ctx, sentinel == sentinel_orig);
  }

  // 5. Same prompt / different committed suffix, cursor mismatch, and template mismatch rejection.
  {
    const std::string suff_path = (dir / "session_suffix.inkv").string();
    const std::vector<std::int32_t> prompt_only = {10, 20, 30};
    const std::vector<std::int32_t> committed_a = {10, 20, 30, 101, 102};
    const std::vector<std::int32_t> committed_b = {10, 20, 30, 101, 999};
    const Sha256Digest sha_a = hash_committed_tokens_v1(committed_a, 5);
    const Sha256Digest sha_b = hash_committed_tokens_v1(committed_b, 5);
    const Sha256Digest sha_prompt_only = hash_committed_tokens_v1(prompt_only, 3);
    const Sha256Digest sha_cursor_wrong = hash_committed_tokens_v1(committed_a, 6);
    const Sha256Digest ns_tmpl_chat = hash_namespace_template_v1("chat-v1", "inkling_chat_v1");
    const Sha256Digest ns_tmpl_raw = hash_namespace_template_v1("chat-v1", "raw");

    KvStateSnapshot suff_snap = snap;
    suff_snap.pos = 5;
    suff_snap.prompt_sha256 = sha_a;
    suff_snap.namespace_sha256 = ns_tmpl_chat;
    suff_snap.full_positions = {0, 1, 2, 3, 4};
    INKLING_CHK(ctx, KvCheckpointStore::save_v1(suff_path, prod, num, suff_snap, &err) ==
                         INKLING_OK);

    KvStateSnapshot sentinel = snap;
    sentinel.pos = 999;
    const KvStateSnapshot sentinel_orig = sentinel;

    INKLING_CHK(ctx, KvCheckpointStore::load_v1(suff_path, reader, num, sha_b, ns_tmpl_chat, 1,
                                                &sentinel, &err) == INKLING_ERR_CKPT_CORRUPT);
    INKLING_CHK(ctx, sentinel == sentinel_orig);
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(suff_path, reader, num, sha_prompt_only,
                                                ns_tmpl_chat, 1, &sentinel,
                                                &err) == INKLING_ERR_CKPT_CORRUPT);
    INKLING_CHK(ctx, sentinel == sentinel_orig);
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(suff_path, reader, num, sha_cursor_wrong,
                                                ns_tmpl_chat, 1, &sentinel,
                                                &err) == INKLING_ERR_CKPT_CORRUPT);
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(suff_path, reader, num, sha_a, ns_tmpl_raw, 1,
                                                &sentinel, &err) == INKLING_ERR_CKPT_CORRUPT);

    KvStateSnapshot exact_loaded{};
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(suff_path, reader, num, sha_a, ns_tmpl_chat, 1,
                                                &exact_loaded, &err) == INKLING_OK);
    INKLING_CHK(ctx, exact_loaded.pos == 5 && exact_loaded.full_positions.size() == 5);
  }

  // 6. Full-vocab boundary-logit round-trip, token argmax selection, tolerance drift & corruption.
  {
    const std::string blog_path = (dir / "session_blogits.inkv").string();
    constexpr std::size_t kTestVocab = 4096;
    const std::vector<std::int32_t> committed = {1, 2, 3, 4, 5, 6};
    const Sha256Digest c_sha = hash_committed_tokens_v1(committed, 6);
    const Sha256Digest t_sha = hash_namespace_template_v1("chat-v1", "inkling_chat_v1");

    std::vector<float> expected_logits(kTestVocab, -2.5f);
    for (std::size_t i = 0; i < kTestVocab; ++i) {
      expected_logits[i] = static_cast<float>((static_cast<int>(i % 97) - 48) * 0.1f);
    }
    expected_logits[2718] = 19.25f;

    KvStateSnapshot bs = snap;
    bs.pos = 6;
    bs.prompt_sha256 = c_sha;
    bs.namespace_sha256 = t_sha;
    bs.full_positions = {0, 1, 2, 3, 4, 5};
    bs.boundary_logits = expected_logits;
    INKLING_CHK(ctx, KvCheckpointStore::save_v1(blog_path, prod, num, bs, &err) == INKLING_OK);

    KvStateSnapshot b_loaded{};
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(blog_path, reader, num, c_sha, t_sha, 1,
                                                &b_loaded, &err) == INKLING_OK);
    std::int32_t sel_tok = -1;
    double max_diff = -1.0;
    INKLING_CHK(ctx, validate_boundary_logits_v1(b_loaded.boundary_logits, expected_logits,
                                                 kTestVocab, 1e-5, &sel_tok, &max_diff, &err) ==
                         INKLING_OK);
    INKLING_CHK(ctx, sel_tok == 2718 && max_diff == 0.0);

    // Drift > 1e-5 even when argmax remains unchanged must fail boundary-logit gate.
    auto drifted = b_loaded.boundary_logits;
    drifted[1618] += 2.0e-5f;
    INKLING_CHK(ctx, validate_boundary_logits_v1(drifted, expected_logits, kTestVocab, 1e-5,
                                                 &sel_tok, &max_diff, &err) ==
                         INKLING_ERR_CKPT_CORRUPT);
    INKLING_CHK(ctx, max_diff > 1e-5);

    // Incomplete top-5 score vector instead of full vocab must fail.
    const std::vector<float> partial_five = {19.25f, 4.8f, 4.7f, 4.6f, 4.5f};
    INKLING_CHK(ctx, validate_boundary_logits_v1(partial_five, expected_logits, kTestVocab, 1e-5,
                                                 &sel_tok, &max_diff, &err) ==
                         INKLING_ERR_CKPT_CORRUPT);

    // Non-finite boundary logit must fail.
    auto nan_logits = b_loaded.boundary_logits;
    nan_logits[123] = std::numeric_limits<float>::quiet_NaN();
    INKLING_CHK(ctx, validate_boundary_logits_v1(nan_logits, expected_logits, kTestVocab, 1e-5,
                                                 &sel_tok, &max_diff, &err) ==
                         INKLING_ERR_CKPT_CORRUPT);

    // Corrupt a byte inside the boundary_logits region on disk -> load_v1 must reject.
    const auto bsz = fs::file_size(blog_path);
    {
      const int cfd = ::open(blog_path.c_str(), O_RDWR);
      std::uint8_t b = 0;
      INKLING_CHK(ctx, ::pread(cfd, &b, 1, static_cast<off_t>(bsz - 16)) == 1);
      b ^= 0x10u;
      INKLING_CHK(ctx, ::pwrite(cfd, &b, 1, static_cast<off_t>(bsz - 16)) == 1);
      ::close(cfd);
    }
    KvStateSnapshot untouched = bs;
    INKLING_CHK(ctx, KvCheckpointStore::load_v1(blog_path, reader, num, c_sha, t_sha, 1,
                                                &untouched, &err) == INKLING_ERR_CKPT_CORRUPT);
    INKLING_CHK(ctx, untouched == bs);
  }

  std::error_code ec;
  fs::remove_all(dir, ec);
  return ctx.res;
}

std::string run_all_contract_suites_json(const std::string& work_dir, int* out_total_failed) {
  std::vector<SuiteResult> suites;
  suites.push_back(run_memory_budget_suite());
  suites.push_back(run_staging_ring_suite(work_dir));
  suites.push_back(run_kv_checkpoint_suite(work_dir));

  int total_passed = 0;
  int total_failed = 0;
  for (const auto& s : suites) {
    total_passed += s.passed;
    total_failed += s.failed;
  }
  if (out_total_failed) *out_total_failed = total_failed;

  std::ostringstream os;
  os << "{\"total_passed\":" << total_passed << ",\"total_failed\":" << total_failed
     << ",\"suites\":[";
  for (std::size_t i = 0; i < suites.size(); ++i) {
    if (i > 0) os << ",";
    const auto& s = suites[i];
    os << "{\"name\":\"" << json_esc(s.suite_name) << "\",\"passed\":" << s.passed
       << ",\"failed\":" << s.failed << ",\"details\":\"" << json_esc(s.details) << "\"}";
  }
  os << "]}";
  return os.str();
}

}  // namespace inkling::tests
