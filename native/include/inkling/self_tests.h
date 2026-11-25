#pragma once

#include <string>

namespace inkling::tests {

struct SuiteResult {
  std::string suite_name;
  int passed = 0;
  int failed = 0;
  std::string details;
};

SuiteResult run_memory_budget_suite();
SuiteResult run_staging_ring_suite(const std::string& work_dir);
SuiteResult run_kv_checkpoint_suite(const std::string& work_dir);

// Runs all three contract suites inside `work_dir` and returns a compact JSON summary.
std::string run_all_contract_suites_json(const std::string& work_dir, int* out_total_failed);

}  // namespace inkling::tests
