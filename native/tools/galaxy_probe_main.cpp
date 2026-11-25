#include "inkling/probe.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  inkling::ProbeOptions opts;
  std::string out_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--work-dir" && i + 1 < argc) {
      opts.work_dir = argv[++i];
    } else if (arg == "--ufs-mb" && i + 1 < argc) {
      opts.ufs_mb = static_cast<std::uint32_t>(std::strtoul(argv[++i], nullptr, 10));
    } else if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
    } else if (arg == "--allow-host-gpu-probe") {
      opts.probe_vulkan = true;
    } else if (arg == "--skip-vulkan") {
      opts.probe_vulkan = false;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: inkling_galaxy_probe [--work-dir DIR] [--ufs-mb N] [--out FILE] "
                   "[--skip-vulkan] [--allow-host-gpu-probe]\n";
      return 0;
    }
  }

  const std::string json = inkling::run_device_probe_json(opts);
  if (!out_path.empty()) {
    std::ofstream ofs(out_path);
    if (!ofs.good()) {
      std::cerr << "Failed to write output file: " << out_path << "\n";
      return 1;
    }
    ofs << json << "\n";
  } else {
    std::cout << json << "\n";
  }
  return 0;
}
