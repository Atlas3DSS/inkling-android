#pragma once

#include "inkling/memory_budget.h"
#include "inkling/runtime_c.h"
#include "inkling/sha256.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace inkling {

struct ChunkManifestEntry {
  std::uint64_t offset = 0;
  std::size_t length = 0;
  Sha256Digest sha256{};
};

// Pins full 256-bit SHA-256 identity directly to the immutable opened file descriptor
// (never re-opens by path after verification, preventing path-swap TOCTOU).
class PackHandle {
 public:
  ~PackHandle();
  PackHandle(const PackHandle&) = delete;
  PackHandle& operator=(const PackHandle&) = delete;

  static bool open_verified_file(const std::string& path, std::shared_ptr<PackHandle>* out,
                                 std::string* err = nullptr);

  static bool open_chunk_manifest(const std::string& path, const Sha256Digest& pack_sha256,
                                  std::vector<ChunkManifestEntry> chunks,
                                  std::shared_ptr<PackHandle>* out, std::string* err = nullptr);

  int fd() const noexcept { return fd_; }
  std::uint64_t file_size() const noexcept { return file_size_; }
  const Sha256Digest& pack_sha256() const noexcept { return pack_sha256_; }
  std::uint64_t pack_revision_hint() const noexcept { return pack_revision_hint_; }
  bool is_chunk_manifest() const noexcept { return !chunks_.empty(); }

  // Reads [offset, offset + len) from the opened immutable fd (with POSIX_FADV_DONTNEED).
  // If opened with a chunk manifest, verifies every intersecting chunk digest before returning.
  bool read_verified_range(std::uint64_t offset, std::size_t len, void* dst,
                           std::uint64_t* out_logical_bytes, std::string* err = nullptr) const;

 private:
  PackHandle(int fd, std::uint64_t file_size, Sha256Digest pack_sha256,
             std::vector<ChunkManifestEntry> chunks);

  int fd_ = -1;
  std::uint64_t file_size_ = 0;
  Sha256Digest pack_sha256_{};
  std::uint64_t pack_revision_hint_ = 0;
  std::vector<ChunkManifestEntry> chunks_;
};

enum class SlotState : std::uint8_t {
  Free = 0,
  LoadingIo = 1,
  Ready = 2,
  InFlightGpu = 3,
  CancellingIo = 4,
  Retired = 5,
};

struct RingSlot {
  std::uint32_t slot_id = 0;
  std::uint64_t generation = 0;
  Sha256Digest pack_sha256{};
  std::uint64_t pack_revision_hint = 0;
  std::int32_t layer_id = -1;
  std::int32_t expert_begin = -1;
  std::int32_t expert_end = -1;
  std::uint32_t subbuf_idx = 0;
  std::uint64_t byte_offset = 0;
  std::uint64_t byte_length = 0;
  std::uint64_t aligned_offset = 0;
  std::uint64_t aligned_length = 0;
  SlotState state = SlotState::Free;
  std::uint64_t gpu_compute_timeline_val = 0;
  std::uint64_t gpu_transfer_timeline_val = 0;
  std::uint64_t last_used_step = 0;
};

class IRingMemoryOps {
 public:
  virtual ~IRingMemoryOps() = default;
  virtual bool is_host_coherent() const noexcept = 0;
  virtual std::uint64_t non_coherent_atom_size() const noexcept = 0;
  virtual std::uint8_t* mapped_ptr(std::uint32_t subbuf_idx, std::uint64_t offset) noexcept = 0;
  virtual bool requires_bounce_buffer() const noexcept = 0;
  virtual std::uint8_t* bounce_ptr(std::uint32_t bounce_idx) noexcept = 0;
  virtual std::uint64_t bounce_buffer_bytes() const noexcept = 0;
  virtual bool flush_non_coherent_range(std::uint32_t subbuf_idx, std::uint64_t aligned_offset,
                                        std::uint64_t aligned_length) = 0;
  virtual bool invalidate_non_coherent_range(std::uint32_t subbuf_idx,
                                             std::uint64_t aligned_offset,
                                             std::uint64_t aligned_length) = 0;
  virtual bool copy_bounce_to_device(std::uint32_t bounce_idx, std::uint32_t subbuf_idx,
                                     std::uint64_t dst_offset, std::uint64_t len,
                                     std::uint64_t* out_transfer_timeline_val) = 0;
};

class IRingSyncOps {
 public:
  virtual ~IRingSyncOps() = default;
  virtual std::uint64_t query_compute_timeline_completed() const noexcept = 0;
  virtual std::uint64_t query_transfer_timeline_completed() const noexcept = 0;
};

class IRingIoInterceptor {
 public:
  virtual ~IRingIoInterceptor() = default;
  // Invoked inside the I/O worker right before pread; returning false signals abort/cancel.
  virtual bool before_pread(std::uint32_t slot_id, std::uint64_t generation,
                            const std::atomic<bool>& cancel_flag) = 0;
  // Invoked when cancellation is requested so blocking interceptors wake promptly.
  virtual void on_cancel(std::uint32_t slot_id) noexcept { (void)slot_id; }
};

struct StagingRingConfig {
  std::uint32_t num_slots = 0;
  std::uint64_t slot_stride_bytes = 0;
  std::uint64_t subbuffer_bytes = 0;
  std::uint32_t num_bounce_buffers = 0;
  std::uint64_t bounce_buffer_bytes = 0;
};

class StagingRingController {
 public:
  StagingRingController(const StagingRingConfig& cfg, std::shared_ptr<PackHandle> initial_pack,
                        IRingMemoryOps* mem_ops, IRingSyncOps* sync_ops,
                        MemoryBudgetGovernor* budget_gov = nullptr,
                        IRingIoInterceptor* io_interceptor = nullptr);
  ~StagingRingController();

  StagingRingController(const StagingRingController&) = delete;
  StagingRingController& operator=(const StagingRingController&) = delete;

  inkling_status_t validate_layout_and_budget(std::string* out_reason) const;

  // Starts async read of [file_offset, file_offset + byte_length) from active pack into slot_id.
  // Fails loudly if slot is active, GPU timelines have not drained, or pack mismatches.
  inkling_status_t begin_load(std::uint32_t slot_id, const std::shared_ptr<PackHandle>& pack,
                              std::int32_t layer_id, std::int32_t expert_begin,
                              std::int32_t expert_end, std::uint64_t file_offset,
                              std::uint64_t byte_length, std::uint64_t step_seq,
                              std::string* out_reason = nullptr);

  // Waits for any in-flight async I/O on slot_id to actually finish (no detached write possible).
  inkling_status_t wait_io_complete(std::uint32_t slot_id, std::string* out_reason = nullptr);

  // Requests cancellation and joins the I/O worker before returning.
  void cancel_and_join_io(std::uint32_t slot_id);

  inkling_status_t mark_in_flight_gpu(std::uint32_t slot_id, std::uint64_t expected_generation,
                                      std::uint64_t compute_timeline_val,
                                      std::string* out_reason = nullptr);

  bool can_recycle_slot(std::uint32_t slot_id, std::string* out_reason = nullptr) const;

  inkling_status_t recycle_slot(std::uint32_t slot_id, bool cancel_active_io_and_join,
                                std::string* out_reason = nullptr);

  // Cancels/joins all active I/O workers, verifies all GPU compute & transfer timelines drained,
  // increments every slot generation, and binds new_pack.
  inkling_status_t switch_pack(std::shared_ptr<PackHandle> new_pack,
                               std::string* out_reason = nullptr);

  RingSlot slot_snapshot(std::uint32_t slot_id) const;
  std::uint64_t total_logical_pread_bytes() const noexcept {
    return total_logical_pread_bytes_.load(std::memory_order_relaxed);
  }
  std::uint64_t total_non_coherent_flushes() const noexcept {
    return total_non_coherent_flushes_.load(std::memory_order_relaxed);
  }
  std::uint64_t total_bounce_transfers() const noexcept {
    return total_bounce_transfers_.load(std::memory_order_relaxed);
  }

 private:
  struct SlotRuntime {
    RingSlot meta{};
    std::thread worker;
    std::atomic<bool> io_active{false};
    std::atomic<bool> cancel_requested{false};
    inkling_status_t last_io_status = INKLING_OK;
    std::string last_io_error;
  };

  void join_slot_worker_locked(SlotRuntime& sr, std::unique_lock<std::mutex>& lk);
  bool gpu_timelines_complete_locked(const RingSlot& r) const noexcept;

  StagingRingConfig cfg_{};
  std::shared_ptr<PackHandle> active_pack_;
  IRingMemoryOps* mem_ops_ = nullptr;
  IRingSyncOps* sync_ops_ = nullptr;
  MemoryBudgetGovernor* budget_gov_ = nullptr;
  IRingIoInterceptor* io_interceptor_ = nullptr;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::vector<std::unique_ptr<SlotRuntime>> slots_;
  std::uint32_t next_bounce_idx_ = 0;

  std::atomic<std::uint64_t> total_logical_pread_bytes_{0};
  std::atomic<std::uint64_t> total_non_coherent_flushes_{0};
  std::atomic<std::uint64_t> total_bounce_transfers_{0};
};

}  // namespace inkling
