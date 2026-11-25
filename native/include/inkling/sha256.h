#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace inkling {

using Sha256Digest = std::array<std::uint8_t, 32>;

class Sha256Hasher {
 public:
  Sha256Hasher() noexcept { reset(); }
  void reset() noexcept;
  void update(const void* data, std::size_t len) noexcept;
  Sha256Digest finish() noexcept;

 private:
  void transform(const std::uint8_t block[64]) noexcept;
  std::uint32_t h_[8]{};
  std::uint64_t total_bits_ = 0;
  std::uint8_t buf_[64]{};
  std::size_t buf_len_ = 0;
};

Sha256Digest sha256_bytes(const void* data, std::size_t len) noexcept;

bool sha256_range_fd(int fd, std::uint64_t offset, std::size_t len, Sha256Digest* out_digest,
                     std::string* err = nullptr);

bool sha256_fd(int fd, std::uint64_t* out_size, Sha256Digest* out_digest,
               std::string* err = nullptr);

std::string digest_to_hex(const Sha256Digest& digest);
bool hex_to_digest(std::string_view hex, Sha256Digest* out_digest);
bool constant_time_equal(const Sha256Digest& a, const Sha256Digest& b) noexcept;
std::uint64_t digest_lookup_hint_u64(const Sha256Digest& digest) noexcept;

}  // namespace inkling
