#include "inkling/track1_runtime.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct DefaultPrompt {
  const char* id;
  const char* text;
};

constexpr DefaultPrompt kPrompts[] = {
    {"p0_factual",
     "Question: A mobile GPU has 128 MiB per storage-buffer range and 3000 MiB available RAM. "
     "Explain in two concise sentences how sharded expert staging fits under that limit.\nAnswer:"},
    {"p1_code",
     "Write a tiny C++20 helper function `uint64_t align_up_4k(uint64_t x)` that rounds x up "
     "to a 4096-byte boundary:\n```cpp\n"},
    {"p2_long",
     "Context: We are qualifying an Inkling-2-Mini G1 inference pipeline on Android using F16 KV "
     "caches across 6 full-attention layers and 18 sliding-window layers of size 1024. The "
     "storage subsystem uses direct unbuffered pread IO for inactive Mixture-of-Experts weights "
     "while keeping routers, attention projections, and short-convolution state resident in RAM. "
     "Timeline semaphores gate slot recycling so asynchronous file reads never overwrite weights "
     "currently consumed by the shader queue. When context grows from 4096 to 8192 or 16384 tokens, "
     "the process must still preserve at least 700 MiB above the Android lmkd am_threshold.\n"
     "Question: Summarize the three mandatory safety invariants enforced before admitting 8K context.\n1."},
};

void print_usage() {
  std::cout << "Usage: inkling_g1_bench --model PATH [--mode resident|streamed] "
               "[--backend cpu|vulkan] [--ctx N] [--ubatch N] [--batch N] [--threads N] "
               "[--threads-batch N] [--n-predict N] [--ring-mib N] [--staging-cap-mib N] "
               "[--hard-budget-mib N] [--os-headroom-mib N] [--per-heap-reserve-mib N] "
               "[--prompt TEXT | --prompt-index 0|1|2] [--kv-ckpt-dir DIR] "
               "[--test-kv-ckpt 0|1] [--odirect 0|1] [--dontneed 0|1] [--verify-sha 0|1] "
               "[--repack 0|1] [--allow-host-vulkan] [--out FILE]\n";
}

}  // namespace

int main(int argc, char** argv) {
  inkling::Track1RunConfig cfg;
  int prompt_index = 0;
  std::string custom_prompt;
  std::string out_path;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc) cfg.model_path = argv[++i];
    else if (arg == "--mode" && i + 1 < argc) {
      const std::string m = argv[++i];
      cfg.mode = (m == "resident") ? inkling::Track1Mode::Resident : inkling::Track1Mode::Streamed;
    } else if (arg == "--backend" && i + 1 < argc) {
      const std::string b = argv[++i];
      cfg.backend = (b == "vulkan") ? inkling::Track1Backend::Vulkan : inkling::Track1Backend::Cpu;
    } else if (arg == "--ctx" && i + 1 < argc) {
      cfg.n_ctx = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--ubatch" && i + 1 < argc) {
      cfg.n_ubatch = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--batch" && i + 1 < argc) {
      cfg.n_batch = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--threads" && i + 1 < argc) {
      cfg.n_threads = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--threads-batch" && i + 1 < argc) {
      cfg.n_threads_batch = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--n-predict" && i + 1 < argc) {
      cfg.n_predict = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--ring-mib" && i + 1 < argc) {
      cfg.moe_cache_mib = std::strtoull(argv[++i], nullptr, 10);
      if (cfg.staging_ring_cap_mib < cfg.moe_cache_mib) {
        cfg.staging_ring_cap_mib = cfg.moe_cache_mib;
      }
    } else if (arg == "--staging-cap-mib" && i + 1 < argc) {
      cfg.staging_ring_cap_mib = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--hard-budget-mib" && i + 1 < argc) {
      cfg.hard_process_budget_mib = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--os-headroom-mib" && i + 1 < argc) {
      cfg.os_headroom_reserve_mib = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--per-heap-reserve-mib" && i + 1 < argc) {
      cfg.per_heap_reserve_mib = std::strtoull(argv[++i], nullptr, 10);
    } else if (arg == "--prompt" && i + 1 < argc) {
      custom_prompt = argv[++i];
    } else if (arg == "--prompt-index" && i + 1 < argc) {
      prompt_index = std::atoi(argv[++i]);
    } else if (arg == "--kv-ckpt-dir" && i + 1 < argc) {
      cfg.kv_ckpt_dir = argv[++i];
    } else if (arg == "--test-kv-ckpt" && i + 1 < argc) {
      cfg.test_kv_ckpt = (std::atoi(argv[++i]) != 0);
    } else if (arg == "--odirect" && i + 1 < argc) {
      cfg.use_odirect = (std::atoi(argv[++i]) != 0);
    } else if (arg == "--dontneed" && i + 1 < argc) {
      cfg.posix_fadvise_dontneed = (std::atoi(argv[++i]) != 0);
    } else if (arg == "--verify-sha" && i + 1 < argc) {
      cfg.verify_pack_sha256 = (std::atoi(argv[++i]) != 0);
    } else if (arg == "--repack" && i + 1 < argc) {
      cfg.use_extra_bufts = (std::atoi(argv[++i]) != 0);
    } else if (arg == "--allow-host-vulkan") {
      cfg.allow_host_vulkan = true;
    } else if (arg == "--verbose") {
      cfg.quiet_llama_logs = false;
    } else if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    }
  }

  if (cfg.model_path.empty()) {
    print_usage();
    return 2;
  }
  if (!custom_prompt.empty()) {
    cfg.prompt_id = "custom";
    cfg.prompt_text = custom_prompt;
  } else {
    if (prompt_index < 0 || prompt_index >= 3) prompt_index = 0;
    cfg.prompt_id = kPrompts[prompt_index].id;
    cfg.prompt_text = kPrompts[prompt_index].text;
  }

  const inkling::Track1RunResult res = inkling::run_track1_inference(cfg);
  const std::string json = inkling::track1_result_to_json(res, cfg);

  if (!out_path.empty()) {
    std::ofstream ofs(out_path);
    if (!ofs.good()) {
      std::cerr << "Failed to open output file: " << out_path << "\n";
      return 1;
    }
    ofs << json;
  }
  std::cout << json;

  if (res.budget_rejected) {
    return 3;  // Explicit non-crash code distinguishing clean budget refusal from errors.
  }
  return res.passed ? 0 : 1;
}
