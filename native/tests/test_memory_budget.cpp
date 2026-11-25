#include "inkling/self_tests.h"

#include <iostream>

int main() {
  const auto res = inkling::tests::run_memory_budget_suite();
  std::cout << res.suite_name << ": passed=" << res.passed << " failed=" << res.failed << "\n";
  if (!res.details.empty()) std::cerr << res.details << "\n";
  return res.failed == 0 ? 0 : 1;
}
