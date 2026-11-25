#include "inkling/sha256.h"

#include <cerrno>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace inkling {

void Sha256Hasher::reset() noexcept {
  h_[0] = 0x6a09e667u;
  h_[1] = 0xbb67ae85u;
  h_[2] = 0x3c6ef372u;
  h_[3] = 0xa54ff53au;
  h_[4] = 0x510e527fu;
  h_[5] = 0x9b05688cu;
  h_[6] = 0x1f83d9abu;
  h_[7] = 0x5be0cd19u;
  total_bits_ = 0;
  buf_len_ = 0;
}

namespace {

inline std::uint32_t rotr(std::uint32_t x, unsigned n) noexcept {
  return (x >> n) | (x << (32u - n));
}

}  // namespace

void Sha256Hasher::transform(const std::uint8_t block[64]) noexcept {
  static constexpr std::uint32_t k[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  std::uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (std::uint32_t(block[4 * i]) << 24) | (std::uint32_t(block[4 * i + 1]) << 16) |
           (std::uint32_t(block[4 * i + 2]) << 8) | std::uint32_t(block[4 * i + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
  std::uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
  for (int i = 0; i < 64; ++i) {
    const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
    const std::uint32_t ch = (e & f) ^ ((~e) & g);
    const std::uint32_t t1 = hh + S1 + ch + k[i] + w[i];
    const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
    const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const std::uint32_t t2 = S0 + maj;
    hh = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }
  h_[0] += a;
  h_[1] += b;
  h_[2] += c;
  h_[3] += d;
  h_[4] += e;
  h_[5] += f;
  h_[6] += g;
  h_[7] += hh;
}

void Sha256Hasher::update(const void* data, std::size_t len) noexcept {
  if (len == 0 || data == nullptr) return;
  const auto* p = static_cast<const std::uint8_t*>(data);
  total_bits_ += static_cast<std::uint64_t>(len) * 8ull;
  if (buf_len_ > 0) {
    const std::size_t take = std::min(len, std::size_t(64) - buf_len_);
    std::memcpy(buf_ + buf_len_, p, take);
    buf_len_ += take;
    p += take;
    len -= take;
    if (buf_len_ == 64) {
      transform(buf_);
      buf_len_ = 0;
    }
  }
  while (len >= 64) {
    transform(p);
    p += 64;
    len -= 64;
  }
  if (len > 0) {
    std::memcpy(buf_, p, len);
    buf_len_ = len;
  }
}

Sha256Digest Sha256Hasher::finish() noexcept {
  buf_[buf_len_++] = 0x80u;
  if (buf_len_ > 56) {
    std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
    transform(buf_);
    buf_len_ = 0;
  }
  std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
  for (int i = 0; i < 8; ++i) {
    buf_[56 + i] = static_cast<std::uint8_t>((total_bits_ >> (56 - 8 * i)) & 0xffu);
  }
  transform(buf_);
  Sha256Digest out{};
  for (int i = 0; i < 8; ++i) {
    out[4 * i] = static_cast<std::uint8_t>((h_[i] >> 24) & 0xffu);
    out[4 * i + 1] = static_cast<std::uint8_t>((h_[i] >> 16) & 0xffu);
    out[4 * i + 2] = static_cast<std::uint8_t>((h_[i] >> 8) & 0xffu);
    out[4 * i + 3] = static_cast<std::uint8_t>(h_[i] & 0xffu);
  }
  return out;
}

Sha256Digest sha256_bytes(const void* data, std::size_t len) noexcept {
  Sha256Hasher h;
  h.update(data, len);
  return h.finish();
}

bool sha256_range_fd(int fd, std::uint64_t offset, std::size_t len, Sha256Digest* out_digest,
                     std::string* err) {
  if (fd < 0 || out_digest == nullptr) {
    if (err) *err = "sha256_range_fd: invalid fd or output pointer";
    return false;
  }
  Sha256Hasher h;
  std::vector<std::uint8_t> buf(len > 0 ? std::min<std::size_t>(len, 1u << 20) : 1u);
  std::size_t done = 0;
  while (done < len) {
    const std::size_t want = std::min(buf.size(), len - done);
    const ssize_t n = ::pread(fd, buf.data(), want, static_cast<off_t>(offset + done));
    if (n < 0) {
      if (errno == EINTR) continue;
      if (err) *err = std::string("pread failed: ") + std::strerror(errno);
      return false;
    }
    if (n == 0) {
      if (err) *err = "sha256_range_fd: unexpected EOF";
      return false;
    }
    h.update(buf.data(), static_cast<std::size_t>(n));
    done += static_cast<std::size_t>(n);
  }
  *out_digest = h.finish();
  return true;
}

bool sha256_fd(int fd, std::uint64_t* out_size, Sha256Digest* out_digest, std::string* err) {
  if (fd < 0 || out_digest == nullptr) {
    if (err) *err = "sha256_fd: invalid fd or output pointer";
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    if (err) *err = std::string("fstat failed: ") + std::strerror(errno);
    return false;
  }
  if (!S_ISREG(st.st_mode)) {
    if (err) *err = "sha256_fd: fd is not a regular file";
    return false;
  }
  const std::uint64_t fsz = static_cast<std::uint64_t>(st.st_size);
  if (out_size) *out_size = fsz;
  return sha256_range_fd(fd, 0, static_cast<std::size_t>(fsz), out_digest, err);
}

std::string digest_to_hex(const Sha256Digest& digest) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (std::size_t i = 0; i < 32; ++i) {
    out[2 * i] = kHex[(digest[i] >> 4) & 0xfu];
    out[2 * i + 1] = kHex[digest[i] & 0xfu];
  }
  return out;
}

bool hex_to_digest(std::string_view hex, Sha256Digest* out_digest) {
  if (out_digest == nullptr || hex.size() != 64) return false;
  auto val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
  };
  Sha256Digest d{};
  for (std::size_t i = 0; i < 32; ++i) {
    const int hi = val(hex[2 * i]);
    const int lo = val(hex[2 * i + 1]);
    if (hi < 0 || lo < 0) return false;
    d[i] = static_cast<std::uint8_t>((hi << 4) | lo);
  }
  *out_digest = d;
  return true;
}

bool constant_time_equal(const Sha256Digest& a, const Sha256Digest& b) noexcept {
  std::uint8_t diff = 0;
  for (std::size_t i = 0; i < 32; ++i) {
    diff |= static_cast<std::uint8_t>(a[i] ^ b[i]);
  }
  return diff == 0;
}

std::uint64_t digest_lookup_hint_u64(const Sha256Digest& digest) noexcept {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<std::uint64_t>(digest[i]) << (8 * i);
  }
  return v;
}

}  // namespace inkling
