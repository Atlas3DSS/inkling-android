#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "platos_key_projector.h"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "Usage: %s <key.safetensors> <taps_f32.bin> <seq_len> [threads=0] [out_fp16.bin] [iters=5]\n",
                 argv[0]);
    return 2;
  }
  const std::string key_path = argv[1];
  const std::string taps_path = argv[2];
  const int seq_len = std::atoi(argv[3]);
  const int threads = (argc >= 5) ? std::atoi(argv[4]) : 0;
  const std::string out_path = (argc >= 6) ? argv[5] : "";
  const int iters = (argc >= 7) ? std::max(1, std::atoi(argv[6])) : 5;

  try {
    const size_t expect_floats =
        static_cast<size_t>(seq_len) * atlas::plato::kDonorNumTaps * atlas::plato::kDonorHidden;
    std::vector<float> taps(expect_floats);
    std::ifstream ifs(taps_path, std::ios::binary);
    if (!ifs) throw std::runtime_error("Cannot open taps file: " + taps_path);
    ifs.read(reinterpret_cast<char*>(taps.data()), static_cast<std::streamsize>(expect_floats * sizeof(float)));
    if (ifs.gcount() != static_cast<std::streamsize>(expect_floats * sizeof(float))) {
      throw std::runtime_error("Short read on taps file");
    }

    auto t0 = std::chrono::steady_clock::now();
    atlas::plato::NativePlatoKeyProjector proj;
    proj.open(key_path, atlas::plato::kFrozenPrimaryZImageTurboSha256);
    auto t_open = std::chrono::steady_clock::now();
    double open_ms = std::chrono::duration<double, std::milli>(t_open - t0).count();

    // Warmup + timed iterations
    int out_seq = 0;
    auto fp16_bytes = proj.project_taps_to_fp16_bytes(taps.data(), seq_len, false, threads, &out_seq);
    std::vector<double> iter_ms;
    iter_ms.reserve(static_cast<size_t>(iters));
    for (int it = 0; it < iters; ++it) {
      auto a = std::chrono::steady_clock::now();
      fp16_bytes = proj.project_taps_to_fp16_bytes(taps.data(), seq_len, false, threads, &out_seq);
      auto b = std::chrono::steady_clock::now();
      iter_ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
    }
    std::sort(iter_ms.begin(), iter_ms.end());
    double min_ms = iter_ms.front();
    double med_ms = iter_ms[iter_ms.size() / 2];

    atlas::plato::detail::Sha256 sha;
    sha.update(fp16_bytes.data(), fp16_bytes.size());
    std::string payload_sha = sha.final_hex();

    if (!out_path.empty()) {
      std::ofstream ofs(out_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(fp16_bytes.data()),
                static_cast<std::streamsize>(fp16_bytes.size()));
    }

    const double flops = 2.0 * static_cast<double>(seq_len) * proj.d_donor() * proj.d_target();
    const double gflops = (flops / 1e9) / (med_ms / 1e3);
    const double bw_gbs = (static_cast<double>(proj.d_donor()) * proj.d_target() * 2.0 / 1e9) / (med_ms / 1e3);

    std::printf(
        "{\"target_id\":\"%s\",\"key_sha256\":\"%s\",\"seq_len\":%d,\"out_seq_len\":%d,"
        "\"d_donor\":%d,\"d_target\":%d,\"threads\":%d,\"open_sha_mmap_ms\":%.2f,"
        "\"proj_min_ms\":%.2f,\"proj_median_ms\":%.2f,\"eff_gflops\":%.2f,\"eff_weight_bw_gbs\":%.2f,"
        "\"payload_bytes\":%zu,\"payload_sha256\":\"%s\"}\n",
        proj.meta("target_id", "unknown").c_str(),
        proj.key_sha256().c_str(),
        seq_len, out_seq, proj.d_donor(), proj.d_target(), threads,
        open_ms, min_ms, med_ms, gflops, bw_gbs,
        fp16_bytes.size(), payload_sha.c_str());
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "ERROR: %s\n", ex.what());
    return 1;
  }
}
