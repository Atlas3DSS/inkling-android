#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace atlas::plato {

inline constexpr int kDonorHidden = 2304;
inline constexpr int kDonorNumTaps = 4;
inline constexpr int kForbiddenCoord = 2027;
inline constexpr const char* kFrozenPrimaryZImageTurboSha256 =
    "ea18a75d8f03992c3e39fbc3480d69470039fe29c4fa0e525f8500332789bc82";

namespace detail {

// Compact FIPS 180-4 SHA-256 (zero external dependencies)
class Sha256 {
 public:
  Sha256() { reset(); }

  void reset() {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    bit_len_ = 0;
    buf_len_ = 0;
  }

  void update(const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = data[i];
      if (buf_len_ == 64) {
        transform(buf_.data());
        bit_len_ += 512;
        buf_len_ = 0;
      }
    }
  }

  std::string final_hex() {
    bit_len_ += static_cast<uint64_t>(buf_len_) * 8u;
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0;
      transform(buf_.data());
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((bit_len_ >> (i * 8)) & 0xffu);
    }
    transform(buf_.data());
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
      for (int b = 0; b < 4; ++b) {
        uint8_t byte = static_cast<uint8_t>((state_[i] >> ((3 - b) * 8)) & 0xffu);
        out[(i * 4 + b) * 2] = kHex[byte >> 4];
        out[(i * 4 + b) * 2 + 1] = kHex[byte & 0xfu];
      }
    }
    return out;
  }

 private:
  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void transform(const uint8_t block[64]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + s1 + ch + kK[i] + w[i];
      uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = s0 + maj;
      h = g; g = f; f = e; e = d + temp1;
      d = c; c = b; b = a; a = temp1 + temp2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  std::array<uint8_t, 64> buf_{};
  uint64_t bit_len_ = 0;
  size_t buf_len_ = 0;
};

inline float fp16_bits_to_f32(uint16_t bits) noexcept {
  uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  uint32_t exp = (bits >> 10) & 0x1fu;
  uint32_t mant = bits & 0x03ffu;
  uint32_t fbits = 0;
  if (exp == 0) {
    if (mant == 0) {
      fbits = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      fbits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 0x1fu) {
    fbits = (mant == 0) ? (sign | 0x7f800000u) : (sign | 0x7fc00000u | (mant << 13));
  } else {
    fbits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &fbits, sizeof(out));
  return out;
}

inline uint16_t f32_to_fp16_bits_rne(float value) noexcept {
  uint32_t fbits = 0;
  std::memcpy(&fbits, &value, sizeof(fbits));
  uint32_t sign = (fbits >> 16) & 0x8000u;
  uint32_t exp = (fbits >> 23) & 0xffu;
  uint32_t mant = fbits & 0x007fffffu;
  if (exp == 0xffu) {
    return (mant == 0) ? static_cast<uint16_t>(sign | 0x7c00u)
                       : static_cast<uint16_t>(sign | 0x7e00u | (mant >> 13));
  }
  int unbiased = static_cast<int>(exp) - 127;
  if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7c00u);
  if (unbiased >= -14) {
    uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t h_mant = mant >> 13;
    uint32_t rem = mant & 0x1fffu;
    bool round_up = rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0);
    uint32_t out = sign | (h_exp << 10) | h_mant;
    if (round_up) out += 1u;
    return static_cast<uint16_t>(out);
  }
  if (unbiased >= -25) {
    uint32_t full_mant = mant | 0x00800000u;
    int shift = -14 - unbiased + 13;
    uint32_t h_mant = full_mant >> shift;
    uint32_t mask = (1u << shift) - 1u;
    uint32_t half = 1u << (shift - 1);
    uint32_t rem = full_mant & mask;
    bool round_up = rem > half || (rem == half && (h_mant & 1u) != 0);
    uint32_t out = sign | h_mant;
    if (round_up) out += 1u;
    return static_cast<uint16_t>(out);
  }
  return static_cast<uint16_t>(sign);
}

inline const std::array<float, 65536>& fp16_lut() noexcept {
  static const std::array<float, 65536> kLut = []() {
    std::array<float, 65536> t{};
    for (int i = 0; i < 65536; ++i) t[i] = fp16_bits_to_f32(static_cast<uint16_t>(i));
    return t;
  }();
  return kLut;
}

struct TensorMeta {
  std::string dtype;
  std::vector<int64_t> shape;
  uint64_t start = 0;
  uint64_t end = 0;

  uint64_t numel() const {
    uint64_t acc = 1;
    for (int64_t d : shape) acc *= static_cast<uint64_t>(d);
    return acc;
  }
};

// Minimal strict JSON parser for safetensors headers (object / string / int64 / array)
class HeaderJsonParser {
 public:
  explicit HeaderJsonParser(const std::string& s) : s_(s) {}

  void parse_header(std::map<std::string, std::string>& metadata,
                    std::map<std::string, TensorMeta>& tensors) {
    expect('{');
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      return;
    }
    while (true) {
      std::string key = read_string();
      expect(':');
      if (key == "__metadata__") {
        parse_string_map(metadata);
      } else {
        tensors[key] = parse_tensor_meta();
      }
      skip_ws();
      if (peek() == ',') {
        ++pos_;
      } else {
        break;
      }
    }
    expect('}');
  }

 private:
  void skip_ws() {
    while (pos_ < s_.size() &&
           (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
      ++pos_;
    }
  }
  char peek() {
    skip_ws();
    return pos_ < s_.size() ? s_[pos_] : '\0';
  }
  void expect(char c) {
    skip_ws();
    if (pos_ >= s_.size() || s_[pos_] != c) {
      throw std::runtime_error(std::string("Safetensors JSON parse error: expected '") + c + "'");
    }
    ++pos_;
  }
  std::string read_string() {
    expect('"');
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos_ >= s_.size()) throw std::runtime_error("Unterminated escape in header JSON");
        char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated string in header JSON");
  }
  int64_t read_int64() {
    skip_ws();
    size_t start = pos_;
    if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
    while (pos_ < s_.size() && s_[pos_] >= '0' && s_[pos_] <= '9') ++pos_;
    if (pos_ == start) throw std::runtime_error("Expected integer in header JSON");
    return std::stoll(s_.substr(start, pos_ - start));
  }
  std::vector<int64_t> read_int_array() {
    expect('[');
    std::vector<int64_t> out;
    if (peek() == ']') {
      ++pos_;
      return out;
    }
    while (true) {
      out.push_back(read_int64());
      skip_ws();
      if (peek() == ',') {
        ++pos_;
      } else {
        break;
      }
    }
    expect(']');
    return out;
  }
  void parse_string_map(std::map<std::string, std::string>& out) {
    expect('{');
    if (peek() == '}') {
      ++pos_;
      return;
    }
    while (true) {
      std::string k = read_string();
      expect(':');
      std::string v = read_string();
      out[k] = v;
      skip_ws();
      if (peek() == ',') {
        ++pos_;
      } else {
        break;
      }
    }
    expect('}');
  }
  TensorMeta parse_tensor_meta() {
    TensorMeta tm;
    expect('{');
    if (peek() == '}') {
      ++pos_;
      return tm;
    }
    while (true) {
      std::string k = read_string();
      expect(':');
      if (k == "dtype") {
        tm.dtype = read_string();
      } else if (k == "shape") {
        tm.shape = read_int_array();
      } else if (k == "data_offsets") {
        auto offs = read_int_array();
        if (offs.size() != 2 || offs[0] < 0 || offs[1] < offs[0]) {
          throw std::runtime_error("Invalid data_offsets in safetensors header");
        }
        tm.start = static_cast<uint64_t>(offs[0]);
        tm.end = static_cast<uint64_t>(offs[1]);
      } else {
        throw std::runtime_error("Unexpected tensor field in safetensors header: " + k);
      }
      skip_ws();
      if (peek() == ',') {
        ++pos_;
      } else {
        break;
      }
    }
    expect('}');
    return tm;
  }

  const std::string& s_;
  size_t pos_ = 0;
};

inline uint64_t dtype_elem_bytes(const std::string& dt) {
  if (dt == "F16" || dt == "BF16") return 2;
  if (dt == "F32") return 4;
  if (dt == "F64") return 8;
  throw std::runtime_error("Unsupported safetensors dtype: " + dt);
}

inline std::vector<float> decode_tensor_f32(const uint8_t* data_base, const TensorMeta& tm) {
  const size_t n = static_cast<size_t>(tm.numel());
  std::vector<float> out(n);
  const uint8_t* ptr = data_base + tm.start;
  if (tm.dtype == "F16") {
    const auto& lut = fp16_lut();
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(ptr);
    for (size_t i = 0; i < n; ++i) out[i] = lut[p16[i]];
  } else if (tm.dtype == "F32") {
    std::memcpy(out.data(), ptr, n * sizeof(float));
  } else if (tm.dtype == "F64") {
    const double* p64 = reinterpret_cast<const double*>(ptr);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<float>(p64[i]);
  } else {
    throw std::runtime_error("Unsupported dtype for vector decode: " + tm.dtype);
  }
  return out;
}

}  // namespace detail

/**
 * Zero-copy mmap `platos_key_v2` `.safetensors` projector with multi-threaded ARMv8.2-A NEON FP16 acceleration.
 *
 * Computes: y_hat = target_mean + scale * ((x - donor_mean) @ R)
 * Enforces fail-closed file SHA-256 verification and fail-closed `d_2027 == 0.0` check on donor taps.
 */
class NativePlatoKeyProjector {
 public:
  ~NativePlatoKeyProjector() { close(); }
  NativePlatoKeyProjector(const NativePlatoKeyProjector&) = delete;
  NativePlatoKeyProjector& operator=(const NativePlatoKeyProjector&) = delete;

  NativePlatoKeyProjector() = default;

  void open(const std::string& path, const std::string& expected_sha256 = "") {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) throw std::runtime_error("Failed to open Plato Key file: " + path);
    struct stat st {};
    if (::fstat(fd_, &st) != 0 || st.st_size <= 16) {
      close();
      throw std::runtime_error("Invalid Plato Key file size: " + path);
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* addr = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (addr == MAP_FAILED) {
      close();
      throw std::runtime_error("mmap failed for Plato Key file: " + path);
    }
    mapped_ = static_cast<const uint8_t*>(addr);
    ::madvise(addr, file_size_, MADV_SEQUENTIAL);

    // Fail-closed full-file SHA-256 verification
    detail::Sha256 hasher;
    hasher.update(mapped_, file_size_);
    key_sha256_ = hasher.final_hex();
    if (!expected_sha256.empty() && key_sha256_ != expected_sha256) {
      close();
      throw std::runtime_error("Plato Key SHA-256 mismatch: " + key_sha256_ + " != " + expected_sha256);
    }

    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, mapped_, 8);
    if (hdr_len < 2 || hdr_len > (16ull << 20) || 8ull + hdr_len > file_size_) {
      close();
      throw std::runtime_error("Invalid safetensors header_len");
    }
    std::string hdr_str(reinterpret_cast<const char*>(mapped_ + 8), static_cast<size_t>(hdr_len));
    std::map<std::string, detail::TensorMeta> tensors;
    detail::HeaderJsonParser parser(hdr_str);
    parser.parse_header(metadata_, tensors);

    const uint8_t* data_base = mapped_ + 8 + hdr_len;
    const uint64_t data_len = static_cast<uint64_t>(file_size_) - (8ull + hdr_len);
    for (const auto& [name, tm] : tensors) {
      uint64_t eb = detail::dtype_elem_bytes(tm.dtype);
      if (tm.end > data_len || (tm.end - tm.start) != tm.numel() * eb) {
        close();
        throw std::runtime_error("Corrupt tensor bounds for " + name);
      }
    }

    auto need = [&](const std::string& k) -> const detail::TensorMeta& {
      auto it = tensors.find(k);
      if (it == tensors.end()) {
        close();
        throw std::runtime_error("Missing required tensor in Plato Key: " + k);
      }
      return it->second;
    };
    const auto& r_tm = need("R");
    const auto& dm_tm = need("donor_mean");
    const auto& tm_tm = need("target_mean");
    const auto& sc_tm = need("scale");

    if (r_tm.shape.size() != 2 || r_tm.dtype != "F16") {
      close();
      throw std::runtime_error("Expected 2D F16 tensor R");
    }
    d_donor_ = static_cast<int>(r_tm.shape[0]);
    d_target_ = static_cast<int>(r_tm.shape[1]);
    if (dm_tm.numel() != static_cast<uint64_t>(d_donor_) ||
        tm_tm.numel() != static_cast<uint64_t>(d_target_) ||
        sc_tm.numel() != 1) {
      close();
      throw std::runtime_error("Incompatible Plato Key tensor dimensions");
    }

    r_f16_ = reinterpret_cast<const uint16_t*>(data_base + r_tm.start);
    donor_mean_ = detail::decode_tensor_f32(data_base, dm_tm);
    target_mean_ = detail::decode_tensor_f32(data_base, tm_tm);
    scale_ = detail::decode_tensor_f32(data_base, sc_tm)[0];

    auto it_pre = tensors.find("prefix_embeds");
    if (it_pre != tensors.end()) {
      if (it_pre->second.shape.size() != 2 || it_pre->second.shape[1] != d_target_) {
        close();
        throw std::runtime_error("Incompatible prefix_embeds shape");
      }
      prefix_tokens_ = static_cast<int>(it_pre->second.shape[0]);
      prefix_embeds_ = detail::decode_tensor_f32(data_base, it_pre->second);
    }
    auto it_suf = tensors.find("suffix_embeds");
    if (it_suf != tensors.end()) {
      if (it_suf->second.shape.size() != 2 || it_suf->second.shape[1] != d_target_) {
        close();
        throw std::runtime_error("Incompatible suffix_embeds shape");
      }
      suffix_tokens_ = static_cast<int>(it_suf->second.shape[0]);
      suffix_embeds_ = detail::decode_tensor_f32(data_base, it_suf->second);
    }
  }

  void close() noexcept {
    if (mapped_) {
      ::munmap(const_cast<uint8_t*>(mapped_), file_size_);
      mapped_ = nullptr;
    }
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
    file_size_ = 0;
    r_f16_ = nullptr;
  }

  const std::string& key_sha256() const noexcept { return key_sha256_; }
  int d_donor() const noexcept { return d_donor_; }
  int d_target() const noexcept { return d_target_; }
  int prefix_tokens() const noexcept { return prefix_tokens_; }
  int suffix_tokens() const noexcept { return suffix_tokens_; }
  std::string meta(const std::string& k, const std::string& fallback = "") const {
    auto it = metadata_.find(k);
    return it == metadata_.end() ? fallback : it->second;
  }

  static void verify_donor_d2027_zero(const float* taps_l4h, int seq_len) {
    if (seq_len < 1 || !taps_l4h) throw std::runtime_error("Invalid donor taps");
    for (int t = 0; t < seq_len; ++t) {
      for (int s = 0; s < kDonorNumTaps; ++s) {
        float v = taps_l4h[(t * kDonorNumTaps + s) * kDonorHidden + kForbiddenCoord];
        if (!std::isfinite(v) || v != 0.0f) {
          throw std::runtime_error("Forbidden Inkling coordinate d_2027 non-zero/non-finite");
        }
      }
    }
  }

  /**
   * Projects `[seq_len, 4, 2304]` taps into `[out_seq_len, d_target]` contiguous FP16 (`<f2`) bytes.
   * Uses multi-threaded sequential row-sliced mmap reads + ARMv8.2-A NEON FP16 FMA when available.
   */
  std::vector<uint8_t> project_taps_to_fp16_bytes(const float* taps_l4h,
                                                  int seq_len,
                                                  bool include_bookends = false,
                                                  int num_threads = 0,
                                                  int* out_seq_len = nullptr) const {
    if (!r_f16_) throw std::runtime_error("Plato Key projector is not open");
    verify_donor_d2027_zero(taps_l4h, seq_len);

    const std::string tap_spec = meta("tap_spec", "concat_all4");
    const int d_in = d_donor_;
    const int d_out = d_target_;

    // Extract & center X_c = X - donor_mean  [seq_len, d_in]
    std::vector<float> centered(static_cast<size_t>(seq_len) * static_cast<size_t>(d_in));
    if (tap_spec == "concat_all4") {
      if (d_in != kDonorNumTaps * kDonorHidden) {
        throw std::runtime_error("concat_all4 requires d_donor=9216");
      }
      for (int t = 0; t < seq_len; ++t) {
        const float* src = taps_l4h + static_cast<size_t>(t) * d_in;
        float* dst = centered.data() + static_cast<size_t>(t) * d_in;
        for (int i = 0; i < d_in; ++i) {
          float v = src[i];
          if (!std::isfinite(v)) throw std::runtime_error("Non-finite donor tap value");
          dst[i] = v - donor_mean_[i];
        }
      }
    } else {
      int slot = -1;
      if (tap_spec == "visit_5") slot = 0;
      else if (tap_spec == "visit_23") slot = 1;
      else if (tap_spec == "visit_41") slot = 2;
      else if (tap_spec == "final_xf_normed") slot = 3;
      else throw std::runtime_error("Unsupported tap_spec: " + tap_spec);
      if (d_in != kDonorHidden) throw std::runtime_error("Single-slot tap requires d_donor=2304");
      for (int t = 0; t < seq_len; ++t) {
        const float* src = taps_l4h + static_cast<size_t>(t * kDonorNumTaps + slot) * kDonorHidden;
        float* dst = centered.data() + static_cast<size_t>(t) * d_in;
        for (int i = 0; i < d_in; ++i) {
          float v = src[i];
          if (!std::isfinite(v)) throw std::runtime_error("Non-finite donor tap value");
          dst[i] = v - donor_mean_[i];
        }
      }
    }

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw < 1) hw = 4;
    // Default to 4 threads: avoids straggler little cores on Android big.LITTLE SoCs
    // (verified fastest on Snapdragon 8 Gen 1 SM8450: 87.25 ms vs 95.65 ms at 6t for 64 tokens).
    int threads = (num_threads > 0) ? num_threads : std::min(4, hw);
    threads = std::max(1, std::min(threads, d_in / 64));

    std::vector<std::vector<float>> partials(
        static_cast<size_t>(threads),
        std::vector<float>(static_cast<size_t>(seq_len) * static_cast<size_t>(d_out), 0.0f));

    auto worker = [&](int tid) {
      const int row_begin = (d_in * tid) / threads;
      const int row_end = (d_in * (tid + 1)) / threads;
      float* acc = partials[static_cast<size_t>(tid)].data();
      alignas(64) std::vector<float> row_f32(static_cast<size_t>(d_out));
      const auto& lut = detail::fp16_lut();

      for (int i = row_begin; i < row_end; ++i) {
        const uint16_t* r_row = r_f16_ + static_cast<size_t>(i) * static_cast<size_t>(d_out);
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        int j = 0;
        for (; j + 8 <= d_out; j += 8) {
          float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(r_row + j));
          vst1q_f32(row_f32.data() + j, vcvt_f32_f16(vget_low_f16(h)));
          vst1q_f32(row_f32.data() + j + 4, vcvt_f32_f16(vget_high_f16(h)));
        }
        for (; j < d_out; ++j) row_f32[j] = lut[r_row[j]];
#else
        for (int j = 0; j < d_out; ++j) row_f32[j] = lut[r_row[j]];
#endif

        // Process 4 tokens per pass so row_f32 stays hot in L1 / vector regs
        int t = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        for (; t + 4 <= seq_len; t += 4) {
          const float c0 = centered[static_cast<size_t>(t) * d_in + i];
          const float c1 = centered[static_cast<size_t>(t + 1) * d_in + i];
          const float c2 = centered[static_cast<size_t>(t + 2) * d_in + i];
          const float c3 = centered[static_cast<size_t>(t + 3) * d_in + i];
          float* a0 = acc + static_cast<size_t>(t) * d_out;
          float* a1 = acc + static_cast<size_t>(t + 1) * d_out;
          float* a2 = acc + static_cast<size_t>(t + 2) * d_out;
          float* a3 = acc + static_cast<size_t>(t + 3) * d_out;
          const float32x4_t vc0 = vdupq_n_f32(c0);
          const float32x4_t vc1 = vdupq_n_f32(c1);
          const float32x4_t vc2 = vdupq_n_f32(c2);
          const float32x4_t vc3 = vdupq_n_f32(c3);
          int k = 0;
          for (; k + 8 <= d_out; k += 8) {
            const float32x4_t r0 = vld1q_f32(row_f32.data() + k);
            const float32x4_t r1 = vld1q_f32(row_f32.data() + k + 4);
            vst1q_f32(a0 + k, vfmaq_f32(vld1q_f32(a0 + k), r0, vc0));
            vst1q_f32(a0 + k + 4, vfmaq_f32(vld1q_f32(a0 + k + 4), r1, vc0));
            vst1q_f32(a1 + k, vfmaq_f32(vld1q_f32(a1 + k), r0, vc1));
            vst1q_f32(a1 + k + 4, vfmaq_f32(vld1q_f32(a1 + k + 4), r1, vc1));
            vst1q_f32(a2 + k, vfmaq_f32(vld1q_f32(a2 + k), r0, vc2));
            vst1q_f32(a2 + k + 4, vfmaq_f32(vld1q_f32(a2 + k + 4), r1, vc2));
            vst1q_f32(a3 + k, vfmaq_f32(vld1q_f32(a3 + k), r0, vc3));
            vst1q_f32(a3 + k + 4, vfmaq_f32(vld1q_f32(a3 + k + 4), r1, vc3));
          }
          for (; k < d_out; ++k) {
            const float rk = row_f32[k];
            a0[k] += c0 * rk; a1[k] += c1 * rk; a2[k] += c2 * rk; a3[k] += c3 * rk;
          }
        }
#endif
        for (; t < seq_len; ++t) {
          const float c = centered[static_cast<size_t>(t) * d_in + i];
          if (c == 0.0f) continue;
          float* at = acc + static_cast<size_t>(t) * d_out;
          int k = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
          const float32x4_t vc = vdupq_n_f32(c);
          for (; k + 8 <= d_out; k += 8) {
            vst1q_f32(at + k, vfmaq_f32(vld1q_f32(at + k), vld1q_f32(row_f32.data() + k), vc));
            vst1q_f32(at + k + 4, vfmaq_f32(vld1q_f32(at + k + 4), vld1q_f32(row_f32.data() + k + 4), vc));
          }
#endif
          for (; k < d_out; ++k) at[k] += c * row_f32[k];
        }
      }
    };

    if (threads == 1) {
      worker(0);
    } else {
      std::vector<std::thread> pool;
      pool.reserve(static_cast<size_t>(threads - 1));
      for (int tid = 1; tid < threads; ++tid) pool.emplace_back(worker, tid);
      worker(0);
      for (auto& th : pool) th.join();
    }

    // Reduce thread partials, apply target_mean + scale * acc, and pack FP16 LE
    const int pre_n = include_bookends ? prefix_tokens_ : 0;
    const int suf_n = include_bookends ? suffix_tokens_ : 0;
    const int total_seq = pre_n + seq_len + suf_n;
    if (out_seq_len) *out_seq_len = total_seq;

    std::vector<uint8_t> out_bytes(static_cast<size_t>(total_seq) * static_cast<size_t>(d_out) * 2u);
    uint16_t* out16 = reinterpret_cast<uint16_t*>(out_bytes.data());

    size_t write_idx = 0;
    if (pre_n > 0) {
      for (float v : prefix_embeds_) out16[write_idx++] = detail::f32_to_fp16_bits_rne(v);
    }
    for (int t = 0; t < seq_len; ++t) {
      const size_t row_off = static_cast<size_t>(t) * static_cast<size_t>(d_out);
      for (int j = 0; j < d_out; ++j) {
        double sum = 0.0;
        for (int tid = 0; tid < threads; ++tid) {
          sum += static_cast<double>(partials[static_cast<size_t>(tid)][row_off + j]);
        }
        double y = static_cast<double>(target_mean_[j]) + static_cast<double>(scale_) * sum;
        if (!std::isfinite(y)) throw std::runtime_error("Non-finite projected embedding");
        uint16_t h = detail::f32_to_fp16_bits_rne(static_cast<float>(y));
        if ((h & 0x7c00u) == 0x7c00u) throw std::runtime_error("FP16 overflow in projected embedding");
        out16[write_idx++] = h;
      }
    }
    if (suf_n > 0) {
      for (float v : suffix_embeds_) out16[write_idx++] = detail::f32_to_fp16_bits_rne(v);
    }
    return out_bytes;
  }

 private:
  int fd_ = -1;
  size_t file_size_ = 0;
  const uint8_t* mapped_ = nullptr;
  const uint16_t* r_f16_ = nullptr;
  std::string key_sha256_;
  std::map<std::string, std::string> metadata_;
  int d_donor_ = 0;
  int d_target_ = 0;
  float scale_ = 1.0f;
  std::vector<float> donor_mean_;
  std::vector<float> target_mean_;
  int prefix_tokens_ = 0;
  std::vector<float> prefix_embeds_;
  int suffix_tokens_ = 0;
  std::vector<float> suffix_embeds_;
};

}  // namespace atlas::plato
