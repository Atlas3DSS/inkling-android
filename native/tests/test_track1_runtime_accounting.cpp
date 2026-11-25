#include "inkling/memory_budget.h"
#include "inkling/track1_runtime.h"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

bool expect_true(bool cond, const char* expr) {
  if (cond) return true;
  std::cerr << "FAIL: " << expr << "\n";
  return false;
}

std::string find_json_number(const std::string& json, const std::string& key) {
  const std::string needle = "\"" + key + "\": ";
  const std::size_t pos = json.find(needle);
  if (pos == std::string::npos) return "";
  std::size_t cur = pos + needle.size();
  std::size_t end = cur;
  while (end < json.size() && (std::isdigit(static_cast<unsigned char>(json[end])) ||
                               json[end] == '-')) {
    ++end;
  }
  return json.substr(cur, end - cur);
}

}  // namespace

int main() {
  int failures = 0;

  // 1. One-output regression: n_predict=1 samples 1 token from prefill without feeding it back.
  {
    inkling::Track1RunConfig cfg;
    cfg.prompt_id = "one_output_regression";
    cfg.n_ctx = 4096;
    cfg.n_predict = 1;
    cfg.fill_prefix_tokens = 260;

    inkling::Track1RunResult res;
    res.passed = true;
    res.backend_name = "vulkan";
    res.mode_name = "streamed";
    res.actual_filled_prefix_tokens = 260;
    res.generated_tokens = {149917};
    res.reserved_graph_measured.max_n_kv = 4096;
    res.executed_live_graph_peak_measured.max_n_kv = 512;

    const inkling::ContextLengthAccounting acc = inkling::compute_context_length_accounting(
        res.actual_filled_prefix_tokens, /*decode_tokens_fed=*/0u,
        static_cast<std::uint32_t>(res.generated_tokens.size()));
    res.decode_tokens_fed = acc.decode_tokens_fed;
    res.emitted_tokens = acc.emitted_tokens;
    res.actual_total_tokens_processed = acc.committed_kv_tokens;
    res.qualified_filled_length_tokens = acc.committed_kv_tokens;
    res.total_sequence_length_including_final_emitted =
        acc.total_sequence_length_including_final_emitted;

    const std::string json = inkling::track1_result_to_json(res, cfg);
    if (!expect_true(find_json_number(json, "actual_filled_prefix_tokens") == "260",
                     "one_output actual_filled_prefix_tokens == 260")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "decode_tokens_fed") == "0",
                     "one_output decode_tokens_fed == 0")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "actual_total_tokens_processed") == "260",
                     "one_output actual_total_tokens_processed == 260")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "committed_kv_length_tokens") == "260",
                     "one_output committed_kv_length_tokens == 260")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "qualified_filled_length_tokens") == "260",
                     "one_output qualified_filled_length_tokens == 260")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "emitted_tokens") == "1",
                     "one_output emitted_tokens == 1")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "total_sequence_length_including_final_emitted") == "261",
                     "one_output total_sequence_length_including_final_emitted == 261")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "executed_graph_n_kv_max") == "512",
                     "one_output executed_graph_n_kv_max == 512")) {
      ++failures;
    }
  }

  // 2. Multi-output regression: 260 prompt + 8 emitted means 7 decode tokens fed -> 267 committed KV.
  {
    inkling::Track1RunConfig cfg;
    cfg.prompt_id = "multi_output_regression";
    cfg.n_ctx = 4096;
    cfg.n_predict = 8;
    cfg.fill_prefix_tokens = 260;

    inkling::Track1RunResult res;
    res.passed = true;
    res.backend_name = "vulkan";
    res.mode_name = "streamed";
    res.actual_filled_prefix_tokens = 260;
    res.generated_tokens = {1, 2, 3, 4, 5, 6, 7, 8};
    res.reserved_graph_measured.max_n_kv = 4096;
    res.executed_live_graph_peak_measured.max_n_kv = 512;

    const inkling::ContextLengthAccounting acc = inkling::compute_context_length_accounting(
        res.actual_filled_prefix_tokens, /*decode_tokens_fed=*/7u,
        static_cast<std::uint32_t>(res.generated_tokens.size()));
    res.decode_tokens_fed = acc.decode_tokens_fed;
    res.emitted_tokens = acc.emitted_tokens;
    res.actual_total_tokens_processed = acc.committed_kv_tokens;
    res.qualified_filled_length_tokens = acc.committed_kv_tokens;
    res.total_sequence_length_including_final_emitted =
        acc.total_sequence_length_including_final_emitted;

    const std::string json = inkling::track1_result_to_json(res, cfg);
    if (!expect_true(find_json_number(json, "decode_tokens_fed") == "7",
                     "multi_output decode_tokens_fed == 7")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "actual_total_tokens_processed") == "267",
                     "multi_output actual_total_tokens_processed == 267")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "committed_kv_length_tokens") == "267",
                     "multi_output committed_kv_length_tokens == 267")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "qualified_filled_length_tokens") == "267",
                     "multi_output qualified_filled_length_tokens == 267")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "emitted_tokens") == "8",
                     "multi_output emitted_tokens == 8")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "total_sequence_length_including_final_emitted") == "268",
                     "multi_output total_sequence_length_including_final_emitted == 268")) {
      ++failures;
    }
    if (!expect_true(find_json_number(json, "executed_graph_n_kv_max") == "512",
                     "multi_output executed_graph_n_kv_max == 512")) {
      ++failures;
    }
  }

  std::cout << "track1_runtime_accounting: failures=" << failures << "\n";
  return failures == 0 ? 0 : 1;
}
