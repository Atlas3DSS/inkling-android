#include "inkling/self_tests.h"

#include <cstdlib>
#include <iostream>

int main() {
  const char* tmp = std::getenv("TMPDIR");
  const auto res = inkling::tests::run_kv_checkpoint_suite(tmp ? tmp : "/tmp");
  std::cout << res.suite_name << ": passed=" << res.passed << " failed=" << res.failed << "\n";
  if (!res.details.empty()) std::cerr << res.details << "\n";
  return res.failed == 0 ? 0 : 1;
}
