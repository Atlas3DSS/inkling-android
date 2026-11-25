#include "inkling/staging_ring.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace inkling {
namespace {

bool pread_exact(int fd, std::uint64_t offset, std::size_t len, void* dst, std::string* err) {
  auto* p = static_cast<std::uint8_t*>(dst);
  std::size_t done = 0;
  while (done < len) {
    const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      if (err) *err = std::string("pread failed: ") + std::strerror(errno);
      return false;
    }
    if (n == 0) {
      if (err) *err = "pread hit unexpected EOF";
      return false;
    }
    done += static_cast<std::size_t>(n);
  }
#ifdef POSIX_FADV_DONTNEED
  (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len),
                        POSIX_FADV_DONTNEED);
#endif
  return true;
}

std::uint64_t align_down(std::uint64_t v, std::uint64_t align) noexcept {
  if (align <= 1) return v;
  return (v / align) * align;
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t align) noexcept {
  if (align <= 1) return v;
  return ((v + align - 1) / align) * align;
}

}  // namespace

PackHandle::PackHandle(int fd, std::uint64_t file_size, Sha256Digest pack_sha256,
                       std::vector<ChunkManifestEntry> chunks)
    : fd_(fd),
      file_size_(file_size),
      pack_sha256_(pack_sha256),
      pack_revision_hint_(digest_lookup_hint_u64(pack_sha256)),
      chunks_(std::move(chunks)) {}

PackHandle::~PackHandle() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool PackHandle::open_verified_file(const std::string& path, std::shared_ptr<PackHandle>* out,
                                    std::string* err) {
  if (out == nullptr) {
    if (err) *err = "open_verified_file: null output pointer";
    return false;
  }
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err) *err = std::string("open failed for ") + path + ": " + std::strerror(errno);
    return false;
  }
  std::uint64_t fsz = 0;
  Sha256Digest digest{};
  if (!sha256_fd(fd, &fsz, &digest, err)) {
    ::close(fd);
    return false;
  }
  *out = std::shared_ptr<PackHandle>(new PackHandle(fd, fsz, digest, {}));
  return true;
}

bool PackHandle::open_chunk_manifest(const std::string& path, const Sha256Digest& pack_sha256,
                                     std::vector<ChunkManifestEntry> chunks,
                                     std::shared_ptr<PackHandle>* out, std::string* err) {
  if (out == nullptr || chunks.empty()) {
    if (err) *err = "open_chunk_manifest: empty chunks or null out";
    return false;
  }
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err) *err = std::string("open failed for ") + path + ": " + std::strerror(errno);
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    if (err) *err = "open_chunk_manifest: fstat failed or not regular file";
    ::close(fd);
    return false;
  }
  const std::uint64_t fsz = static_cast<std::uint64_t>(st.st_size);
  std::sort(chunks.begin(), chunks.end(),
            [](const ChunkManifestEntry& a, const ChunkManifestEntry& b) {
              return a.offset < b.offset;
            });
  std::uint64_t cursor = 0;
  for (const auto& c : chunks) {
    if (c.length == 0 || c.offset != cursor || c.offset + c.length > fsz) {
      if (err) *err = "open_chunk_manifest: non-contiguous or out-of-range chunk entry";
      ::close(fd);
      return false;
    }
    cursor = c.offset + c.length;
  }
  *out = std::shared_ptr<PackHandle>(new PackHandle(fd, fsz, pack_sha256, std::move(chunks)));
  return true;
}

bool PackHandle::read_verified_range(std::uint64_t offset, std::size_t len, void* dst,
                                     std::uint64_t* out_logical_bytes, std::string* err) const {
  if (dst == nullptr && len > 0) {
    if (err) *err = "read_verified_range: null dst";
    return false;
  }
  if (offset > file_size_ || len > file_size_ - offset) {
    if (err) *err = "read_verified_range: range exceeds verified file size";
    return false;
  }
  if (chunks_.empty()) {
    if (!pread_exact(fd_, offset, len, dst, err)) return false;
    if (out_logical_bytes) *out_logical_bytes = len;
    return true;
  }

  // Verify every manifest chunk intersecting [offset, offset + len).
  const std::uint64_t req_end = offset + len;
  std::uint64_t logical = 0;
  std::vector<std::uint8_t> chunk_buf;
  for (const auto& c : chunks_) {
    const std::uint64_t c_end = c.offset + c.length;
    if (c_end <= offset || c.offset >= req_end) continue;

    chunk_buf.resize(c.length);
    if (!pread_exact(fd_, c.offset, c.length, chunk_buf.data(), err)) return false;
    logical += c.length;

    const Sha256Digest got = sha256_bytes(chunk_buf.data(), chunk_buf.size());
    if (!constant_time_equal(got, c.sha256)) {
      if (err) {
        *err = "chunk SHA-256 mismatch at offset " + std::to_string(c.offset);
      }
      return false;
    }
    const std::uint64_t copy_beg = std::max(offset, c.offset);
    const std::uint64_t copy_end = std::min(req_end, c_end);
    std::memcpy(static_cast<std::uint8_t*>(dst) + (copy_beg - offset),
                chunk_buf.data() + (copy_beg - c.offset),
                static_cast<std::size_t>(copy_end - copy_beg));
  }
  if (out_logical_bytes) *out_logical_bytes = logical;
  return true;
}

StagingRingController::StagingRingController(const StagingRingConfig& cfg,
                                             std::shared_ptr<PackHandle> initial_pack,
                                             IRingMemoryOps* mem_ops, IRingSyncOps* sync_ops,
                                             MemoryBudgetGovernor* budget_gov,
                                             IRingIoInterceptor* io_interceptor)
    : cfg_(cfg),
      active_pack_(std::move(initial_pack)),
      mem_ops_(mem_ops),
      sync_ops_(sync_ops),
      budget_gov_(budget_gov),
      io_interceptor_(io_interceptor) {
  const std::uint64_t atom = mem_ops_ ? std::max<std::uint64_t>(1, mem_ops_->non_coherent_atom_size()) : 1;
  slots_.reserve(cfg_.num_slots);
  for (std::uint32_t i = 0; i < cfg_.num_slots; ++i) {
    auto sr = std::make_unique<SlotRuntime>();
    sr->meta.slot_id = i;
    sr->meta.generation = 1;
    sr->meta.state = SlotState::Free;
    const std::uint64_t global_off = static_cast<std::uint64_t>(i) * cfg_.slot_stride_bytes;
    if (cfg_.subbuffer_bytes > 0) {
      sr->meta.subbuf_idx = static_cast<std::uint32_t>(global_off / cfg_.subbuffer_bytes);
      sr->meta.byte_offset = global_off % cfg_.subbuffer_bytes;
    } else {
      sr->meta.subbuf_idx = 0;
      sr->meta.byte_offset = global_off;
    }
    sr->meta.aligned_offset = align_down(sr->meta.byte_offset, atom);
    sr->meta.aligned_length =
        align_up((sr->meta.byte_offset - sr->meta.aligned_offset) + cfg_.slot_stride_bytes, atom);
    slots_.push_back(std::move(sr));
  }
}

StagingRingController::~StagingRingController() {
  std::unique_lock<std::mutex> lk(mu_);
  for (auto& sr : slots_) {
    sr->cancel_requested.store(true, std::memory_order_release);
    join_slot_worker_locked(*sr, lk);
  }
}

void StagingRingController::join_slot_worker_locked(SlotRuntime& sr,
                                                    std::unique_lock<std::mutex>& lk) {
  while (sr.worker.joinable()) {
    std::thread t = std::move(sr.worker);
    const std::uint32_t sid = sr.meta.slot_id;
    const bool cancelled = sr.cancel_requested.load(std::memory_order_acquire);
    lk.unlock();
    if (cancelled && io_interceptor_ != nullptr) {
      io_interceptor_->on_cancel(sid);
    }
    t.join();
    lk.lock();
  }
}

bool StagingRingController::gpu_timelines_complete_locked(const RingSlot& r) const noexcept {
  if (!sync_ops_) return true;
  return sync_ops_->query_compute_timeline_completed() >= r.gpu_compute_timeline_val &&
         sync_ops_->query_transfer_timeline_completed() >= r.gpu_transfer_timeline_val;
}

inkling_status_t StagingRingController::validate_layout_and_budget(std::string* out_reason) const {
  if (cfg_.num_slots == 0 || cfg_.slot_stride_bytes == 0 || mem_ops_ == nullptr ||
      sync_ops_ == nullptr) {
    if (out_reason) *out_reason = "invalid staging ring configuration or null HAL ops";
    return INKLING_ERR_INVALID_ARG;
  }
  const std::uint64_t atom = std::max<std::uint64_t>(1, mem_ops_->non_coherent_atom_size());
  if (!mem_ops_->is_host_coherent() && (cfg_.slot_stride_bytes % atom != 0)) {
    if (out_reason) {
      *out_reason = "non-coherent ring slot_stride_bytes must be a multiple of nonCoherentAtomSize";
    }
    return INKLING_ERR_INVALID_ARG;
  }
  if (mem_ops_->requires_bounce_buffer() &&
      (cfg_.num_bounce_buffers == 0 || cfg_.bounce_buffer_bytes < cfg_.slot_stride_bytes)) {
    if (out_reason) {
      *out_reason = "requires_bounce_buffer=true requires bounce_buffer_bytes >= slot_stride_bytes";
    }
    return INKLING_ERR_INVALID_ARG;
  }
  const std::uint64_t total_ring_bytes =
      static_cast<std::uint64_t>(cfg_.num_slots) * cfg_.slot_stride_bytes;
  if (budget_gov_ != nullptr) {
    AppManagedAccounting acct = budget_gov_->app_managed();
    acct.staging_ring_bytes = total_ring_bytes;
    acct.io_bounce_inflight_bytes =
        mem_ops_->requires_bounce_buffer()
            ? static_cast<std::uint64_t>(cfg_.num_bounce_buffers) * cfg_.bounce_buffer_bytes
            : 0;
    MemoryBudgetGovernor check(budget_gov_->config(), budget_gov_->kv_layout());
    check.set_live_graph(budget_gov_->live_graph());
    check.set_app_managed(acct);
    const AdmissionDecision dec = check.recheck_admission(AdmissionTrigger::InitialLoad);
    if (!dec.admitted) {
      if (out_reason) *out_reason = dec.reason;
      return dec.status;
    }
  }
  return INKLING_OK;
}

inkling_status_t StagingRingController::begin_load(
    std::uint32_t slot_id, const std::shared_ptr<PackHandle>& pack, std::int32_t layer_id,
    std::int32_t expert_begin, std::int32_t expert_end, std::uint64_t file_offset,
    std::uint64_t byte_length, std::uint64_t step_seq, std::string* out_reason) {
  if (slot_id >= slots_.size() || !pack || byte_length == 0 ||
      byte_length > cfg_.slot_stride_bytes) {
    if (out_reason) *out_reason = "begin_load: invalid slot, pack, or byte_length";
    return INKLING_ERR_INVALID_ARG;
  }
  std::unique_lock<std::mutex> lk(mu_);
  if (!active_pack_ || !constant_time_equal(active_pack_->pack_sha256(), pack->pack_sha256())) {
    if (out_reason) {
      *out_reason = "pack identity mismatch: call switch_pack before loading a different pack";
    }
    return INKLING_ERR_PACK_IDENTITY_MISMATCH;
  }
  SlotRuntime& sr = *slots_[slot_id];
  if (sr.io_active.load(std::memory_order_acquire) || sr.meta.state == SlotState::LoadingIo ||
      sr.meta.state == SlotState::CancellingIo || sr.meta.state == SlotState::InFlightGpu ||
      !gpu_timelines_complete_locked(sr.meta)) {
    if (out_reason) *out_reason = "slot is still active in I/O or GPU compute/transfer";
    return INKLING_ERR_SLOT_BUSY;
  }
  join_slot_worker_locked(sr, lk);

  sr.meta.generation += 1;
  const std::uint64_t gen = sr.meta.generation;
  sr.meta.pack_sha256 = pack->pack_sha256();
  sr.meta.pack_revision_hint = pack->pack_revision_hint();
  sr.meta.layer_id = layer_id;
  sr.meta.expert_begin = expert_begin;
  sr.meta.expert_end = expert_end;
  sr.meta.byte_length = byte_length;
  const std::uint64_t atom = std::max<std::uint64_t>(1, mem_ops_->non_coherent_atom_size());
  sr.meta.aligned_offset = align_down(sr.meta.byte_offset, atom);
  sr.meta.aligned_length =
      align_up((sr.meta.byte_offset - sr.meta.aligned_offset) + byte_length, atom);
  sr.meta.state = SlotState::LoadingIo;
  sr.meta.last_used_step = step_seq;
  sr.cancel_requested.store(false, std::memory_order_release);
  sr.io_active.store(true, std::memory_order_release);
  sr.last_io_status = INKLING_OK;
  sr.last_io_error.clear();

  const std::uint32_t subbuf = sr.meta.subbuf_idx;
  const std::uint64_t dst_off = sr.meta.byte_offset;
  const std::uint64_t al_off = sr.meta.aligned_offset;
  const std::uint64_t al_len = sr.meta.aligned_length;
  const std::uint32_t bounce_idx =
      cfg_.num_bounce_buffers > 0 ? (next_bounce_idx_++ % cfg_.num_bounce_buffers) : 0;

  sr.worker = std::thread([this, &sr, pack, slot_id, gen, file_offset, byte_length, subbuf, dst_off,
                           al_off, al_len, bounce_idx]() {
    inkling_status_t status = INKLING_OK;
    std::string err;

    if (io_interceptor_ != nullptr) {
      if (!io_interceptor_->before_pread(slot_id, gen, sr.cancel_requested)) {
        status = INKLING_ERR_CANCELLED;
        err = "I/O cancelled before pread";
      }
    }

    if (status == INKLING_OK && sr.cancel_requested.load(std::memory_order_acquire)) {
      status = INKLING_ERR_CANCELLED;
      err = "I/O cancelled";
    }

    if (status == INKLING_OK) {
      std::uint8_t* dst_ptr = nullptr;
      if (mem_ops_->requires_bounce_buffer()) {
        dst_ptr = mem_ops_->bounce_ptr(bounce_idx);
      } else {
        dst_ptr = mem_ops_->mapped_ptr(subbuf, dst_off);
      }
      if (dst_ptr == nullptr) {
        status = INKLING_ERR_INTERNAL;
        err = "ring memory ops returned null destination pointer";
      } else {
        std::uint64_t logical_bytes = 0;
        if (!pack->read_verified_range(file_offset, static_cast<std::size_t>(byte_length), dst_ptr,
                                       &logical_bytes, &err)) {
          status = INKLING_ERR_IO;
        } else {
          total_logical_pread_bytes_.fetch_add(logical_bytes, std::memory_order_relaxed);
          if (sr.cancel_requested.load(std::memory_order_acquire)) {
            status = INKLING_ERR_CANCELLED;
            err = "I/O cancelled after pread";
          } else if (mem_ops_->requires_bounce_buffer()) {
            std::uint64_t xfer_val = 0;
            if (!mem_ops_->copy_bounce_to_device(bounce_idx, subbuf, dst_off, byte_length,
                                                 &xfer_val)) {
              status = INKLING_ERR_IO;
              err = "copy_bounce_to_device failed";
            } else {
              total_bounce_transfers_.fetch_add(1, std::memory_order_relaxed);
              std::lock_guard<std::mutex> g(mu_);
              sr.meta.gpu_transfer_timeline_val =
                  std::max(sr.meta.gpu_transfer_timeline_val, xfer_val);
            }
          } else if (!mem_ops_->is_host_coherent()) {
            if (!mem_ops_->flush_non_coherent_range(subbuf, al_off, al_len)) {
              status = INKLING_ERR_IO;
              err = "flush_non_coherent_range failed";
            } else {
              total_non_coherent_flushes_.fetch_add(1, std::memory_order_relaxed);
            }
          }
        }
      }
    }

    {
      std::lock_guard<std::mutex> g(mu_);
      sr.last_io_status = status;
      sr.last_io_error = err;
      sr.meta.state = (status == INKLING_OK) ? SlotState::Ready : SlotState::Free;
      sr.io_active.store(false, std::memory_order_release);
    }
    cv_.notify_all();
  });

  return INKLING_OK;
}

inkling_status_t StagingRingController::wait_io_complete(std::uint32_t slot_id,
                                                         std::string* out_reason) {
  if (slot_id >= slots_.size()) {
    if (out_reason) *out_reason = "invalid slot_id";
    return INKLING_ERR_INVALID_ARG;
  }
  std::unique_lock<std::mutex> lk(mu_);
  SlotRuntime& sr = *slots_[slot_id];
  cv_.wait(lk, [&]() { return !sr.io_active.load(std::memory_order_acquire); });
  join_slot_worker_locked(sr, lk);
  if (out_reason && !sr.last_io_error.empty()) *out_reason = sr.last_io_error;
  return sr.last_io_status;
}

void StagingRingController::cancel_and_join_io(std::uint32_t slot_id) {
  if (slot_id >= slots_.size()) return;
  std::unique_lock<std::mutex> lk(mu_);
  SlotRuntime& sr = *slots_[slot_id];
  if (sr.io_active.load(std::memory_order_acquire)) {
    sr.meta.state = SlotState::CancellingIo;
    sr.cancel_requested.store(true, std::memory_order_release);
  }
  join_slot_worker_locked(sr, lk);
  if (sr.meta.state == SlotState::CancellingIo) {
    sr.meta.state = SlotState::Free;
  }
  cv_.notify_all();
}

inkling_status_t StagingRingController::mark_in_flight_gpu(std::uint32_t slot_id,
                                                             std::uint64_t expected_generation,
                                                             std::uint64_t compute_timeline_val,
                                                             std::string* out_reason) {
  if (slot_id >= slots_.size()) {
    if (out_reason) *out_reason = "invalid slot_id";
    return INKLING_ERR_INVALID_ARG;
  }
  std::lock_guard<std::mutex> g(mu_);
  SlotRuntime& sr = *slots_[slot_id];
  if (sr.meta.generation != expected_generation) {
    if (out_reason) *out_reason = "slot generation mismatch";
    return INKLING_ERR_SLOT_BUSY;
  }
  if (sr.io_active.load(std::memory_order_acquire) ||
      (sr.meta.state != SlotState::Ready && sr.meta.state != SlotState::InFlightGpu)) {
    if (out_reason) *out_reason = "slot is not ready for GPU dispatch";
    return INKLING_ERR_SLOT_BUSY;
  }
  sr.meta.state = SlotState::InFlightGpu;
  sr.meta.gpu_compute_timeline_val =
      std::max(sr.meta.gpu_compute_timeline_val, compute_timeline_val);
  return INKLING_OK;
}

bool StagingRingController::can_recycle_slot(std::uint32_t slot_id,
                                             std::string* out_reason) const {
  if (slot_id >= slots_.size()) {
    if (out_reason) *out_reason = "invalid slot_id";
    return false;
  }
  std::lock_guard<std::mutex> g(mu_);
  const SlotRuntime& sr = *slots_[slot_id];
  if (sr.io_active.load(std::memory_order_acquire) || sr.meta.state == SlotState::LoadingIo ||
      sr.meta.state == SlotState::CancellingIo) {
    if (out_reason) *out_reason = "slot I/O still active (must complete or cancel-and-join)";
    return false;
  }
  if (!gpu_timelines_complete_locked(sr.meta)) {
    if (out_reason) *out_reason = "consuming GPU compute or transfer timeline has not completed";
    return false;
  }
  return true;
}

inkling_status_t StagingRingController::recycle_slot(std::uint32_t slot_id,
                                                     bool cancel_active_io_and_join,
                                                     std::string* out_reason) {
  if (slot_id >= slots_.size()) {
    if (out_reason) *out_reason = "invalid slot_id";
    return INKLING_ERR_INVALID_ARG;
  }
  std::unique_lock<std::mutex> lk(mu_);
  SlotRuntime& sr = *slots_[slot_id];

  // Condition 1: I/O must be genuinely finished or cancelled-and-joined.
  if (sr.io_active.load(std::memory_order_acquire)) {
    if (!cancel_active_io_and_join) {
      if (out_reason) *out_reason = "slot I/O still active";
      return INKLING_ERR_SLOT_BUSY;
    }
    sr.meta.state = SlotState::CancellingIo;
    sr.cancel_requested.store(true, std::memory_order_release);
  }
  join_slot_worker_locked(sr, lk);

  // Condition 2: All consuming GPU queues and transfers must have completed.
  if (!gpu_timelines_complete_locked(sr.meta)) {
    if (out_reason) {
      *out_reason = "cannot recycle slot before GPU compute and transfer timelines complete";
    }
    return INKLING_ERR_SLOT_BUSY;
  }

  sr.meta.generation += 1;
  sr.meta.state = SlotState::Free;
  sr.meta.pack_sha256 = {};
  sr.meta.pack_revision_hint = 0;
  sr.meta.layer_id = -1;
  sr.meta.expert_begin = -1;
  sr.meta.expert_end = -1;
  sr.meta.byte_length = 0;
  sr.meta.gpu_compute_timeline_val = 0;
  sr.meta.gpu_transfer_timeline_val = 0;
  return INKLING_OK;
}

inkling_status_t StagingRingController::switch_pack(std::shared_ptr<PackHandle> new_pack,
                                                    std::string* out_reason) {
  if (!new_pack) {
    if (out_reason) *out_reason = "switch_pack: null new_pack";
    return INKLING_ERR_INVALID_ARG;
  }
  std::unique_lock<std::mutex> lk(mu_);
  for (auto& sr : slots_) {
    if (sr->io_active.load(std::memory_order_acquire)) {
      sr->meta.state = SlotState::CancellingIo;
      sr->cancel_requested.store(true, std::memory_order_release);
    }
    join_slot_worker_locked(*sr, lk);
  }
  for (const auto& sr : slots_) {
    if (!gpu_timelines_complete_locked(sr->meta)) {
      if (out_reason) {
        *out_reason = "cannot switch pack while GPU compute or transfer timelines remain active";
      }
      return INKLING_ERR_SLOT_BUSY;
    }
  }
  for (auto& sr : slots_) {
    sr->meta.generation += 1;
    sr->meta.state = SlotState::Free;
    sr->meta.pack_sha256 = {};
    sr->meta.pack_revision_hint = 0;
    sr->meta.layer_id = -1;
    sr->meta.expert_begin = -1;
    sr->meta.expert_end = -1;
    sr->meta.byte_length = 0;
    sr->meta.gpu_compute_timeline_val = 0;
    sr->meta.gpu_transfer_timeline_val = 0;
  }
  active_pack_ = std::move(new_pack);
  return INKLING_OK;
}

RingSlot StagingRingController::slot_snapshot(std::uint32_t slot_id) const {
  std::lock_guard<std::mutex> g(mu_);
  return slots_.at(slot_id)->meta;
}

}  // namespace inkling
