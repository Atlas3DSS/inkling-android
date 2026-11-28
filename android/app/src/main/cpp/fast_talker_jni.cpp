// JNI gateway for Tier 1 on-device Fast Talker (Qwen3.5/3.8-0.8B GGUF on ARM64 KleidiAI via llama.cpp).
// Built as a separate shared library (`libfast_talker_jni.so`) so its KleidiAI/GGML symbols stay
// completely isolated from `libinkling_app_jni.so` (`atlas-ingine-vulkan`).
#include "chat.h"
#include "common.h"
#include "json.h"
#include "llama.h"
#include "sampling.h"

#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr const char* kLogTag = "FastTalkerNative";

std::mutex g_err_mu;
std::string g_last_error;

void set_last_error(const std::string& msg) {
  std::lock_guard<std::mutex> lock(g_err_mu);
  g_last_error = msg;
}

std::string get_last_error() {
  std::lock_guard<std::mutex> lock(g_err_mu);
  return g_last_error;
}

void append_utf8_cp(std::string& out, int cp) {
  if (cp < 0 || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) cp = 0xfffd;
  if (cp <= 0x7f) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7ff) {
    out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else if (cp <= 0xffff) {
    out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
}

std::string jstr_to_cpp(JNIEnv* env, jstring s) {
  if (!s) return "";
  const jsize len = env->GetStringLength(s);
  std::vector<jchar> chars(static_cast<std::size_t>(len));
  if (len > 0) env->GetStringRegion(s, 0, len, chars.data());
  std::string out;
  out.reserve(static_cast<std::size_t>(len));
  for (jsize i = 0; i < len; ++i) {
    int cp = chars[static_cast<std::size_t>(i)];
    if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < len &&
        chars[static_cast<std::size_t>(i + 1)] >= 0xdc00 &&
        chars[static_cast<std::size_t>(i + 1)] <= 0xdfff) {
      cp = 0x10000 + ((cp - 0xd800) << 10) + (chars[static_cast<std::size_t>(++i)] - 0xdc00);
    } else if (cp >= 0xd800 && cp <= 0xdfff) {
      cp = 0xfffd;
    }
    append_utf8_cp(out, cp);
  }
  return out;
}

jstring cpp_to_jstr(JNIEnv* env, const std::string& utf8) {
  std::vector<jchar> chars;
  chars.reserve(utf8.size());
  const std::size_t n = utf8.size();
  for (std::size_t i = 0; i < n;) {
    const unsigned char c0 = static_cast<unsigned char>(utf8[i]);
    uint32_t cp = 0xfffd;
    if (c0 < 0x80u) {
      cp = c0;
      i += 1;
    } else if ((c0 & 0xe0u) == 0xc0u && i + 1 < n &&
               (static_cast<unsigned char>(utf8[i + 1]) & 0xc0u) == 0x80u) {
      cp = ((c0 & 0x1fu) << 6) | (static_cast<unsigned char>(utf8[i + 1]) & 0x3fu);
      i += 2;
    } else if ((c0 & 0xf0u) == 0xe0u && i + 2 < n &&
               (static_cast<unsigned char>(utf8[i + 1]) & 0xc0u) == 0x80u &&
               (static_cast<unsigned char>(utf8[i + 2]) & 0xc0u) == 0x80u) {
      cp = ((c0 & 0x0fu) << 12) |
           ((static_cast<unsigned char>(utf8[i + 1]) & 0x3fu) << 6) |
           (static_cast<unsigned char>(utf8[i + 2]) & 0x3fu);
      i += 3;
    } else if ((c0 & 0xf8u) == 0xf0u && i + 3 < n &&
               (static_cast<unsigned char>(utf8[i + 1]) & 0xc0u) == 0x80u &&
               (static_cast<unsigned char>(utf8[i + 2]) & 0xc0u) == 0x80u &&
               (static_cast<unsigned char>(utf8[i + 3]) & 0xc0u) == 0x80u) {
      cp = ((c0 & 0x07u) << 18) |
           ((static_cast<unsigned char>(utf8[i + 1]) & 0x3fu) << 12) |
           ((static_cast<unsigned char>(utf8[i + 2]) & 0x3fu) << 6) |
           (static_cast<unsigned char>(utf8[i + 3]) & 0x3fu);
      i += 4;
    } else {
      i += 1;
    }
    if (cp <= 0xffffu) {
      chars.push_back(static_cast<jchar>(cp));
    } else if (cp <= 0x10ffffu) {
      const uint32_t v = cp - 0x10000u;
      chars.push_back(static_cast<jchar>(0xd800u + (v >> 10)));
      chars.push_back(static_cast<jchar>(0xdc00u + (v & 0x3ffu)));
    } else {
      chars.push_back(static_cast<jchar>(0xfffdu));
    }
  }
  const jchar empty = 0;
  return env->NewString(chars.empty() ? &empty : chars.data(), static_cast<jsize>(chars.size()));
}

void ensure_llama_backend_init() {
  static std::once_flag once;
  std::call_once(once, []() {
    llama_log_set(
        [](ggml_log_level level, const char* text, void*) {
          if (!text) return;
          if (level != GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_ERROR) return;
          const int prio = (level == GGML_LOG_LEVEL_ERROR) ? ANDROID_LOG_ERROR : ANDROID_LOG_WARN;
          __android_log_print(prio, kLogTag, "%s", text);
        },
        nullptr);
    llama_backend_init();
  });
}

struct FastTalkerSession {
  llama_model* model = nullptr;
  llama_context* ctx = nullptr;
  common_chat_templates_ptr templates;
  std::string model_path;
  int max_ctx = 4096;
  int n_batch = 512;
  std::vector<llama_token> history_tokens;
  std::atomic<bool> cancel_flag{false};
  std::atomic<bool> closed{false};
  std::mutex op_mu;

  ~FastTalkerSession() {
    templates.reset();
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);
  }
};

std::mutex g_sessions_mu;
std::unordered_map<jlong, std::shared_ptr<FastTalkerSession>> g_sessions;
jlong g_next_handle = 1;

std::shared_ptr<FastTalkerSession> lookup_session(jlong handle) {
  std::lock_guard<std::mutex> lock(g_sessions_mu);
  auto it = g_sessions.find(handle);
  return (it == g_sessions.end()) ? nullptr : it->second;
}

bool ends_with_any(const std::string& text, const std::vector<std::string>& stops) {
  for (const auto& s : stops) {
    if (!s.empty() && text.size() >= s.size() &&
        text.compare(text.size() - s.size(), s.size(), s) == 0) {
      return true;
    }
  }
  return false;
}

// Detects exact periodic token loops (e.g. 0.8B repeating the same sentence verbatim).
// Returns the repeating period in tokens (>0) when triggered, or 0 otherwise.
int detect_token_repetition_period(const std::vector<llama_token>& toks) {
  const std::size_t n = toks.size();
  // Short stutter (1..4 tokens repeated 6x consecutively)
  for (std::size_t p = 1; p <= 4; ++p) {
    if (n < p * 6) continue;
    bool all_match = true;
    const std::size_t base = n - p * 6;
    for (std::size_t rep = 1; rep < 6 && all_match; ++rep) {
      for (std::size_t j = 0; j < p; ++j) {
        if (toks[base + j] != toks[base + rep * p + j]) {
          all_match = false;
          break;
        }
      }
    }
    if (all_match) return static_cast<int>(p);
  }
  // Phrase/sentence loop (5..64 tokens repeated 3x consecutively)
  const std::size_t max_p = std::min<std::size_t>(64, n / 3);
  for (std::size_t p = 5; p <= max_p; ++p) {
    bool all_match = true;
    const std::size_t base = n - p * 3;
    for (std::size_t rep = 1; rep < 3 && all_match; ++rep) {
      for (std::size_t j = 0; j < p; ++j) {
        if (toks[base + j] != toks[base + rep * p + j]) {
          all_match = false;
          break;
        }
      }
    }
    if (all_match) return static_cast<int>(p);
  }
  return 0;
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_atlas3d_inkling_mobile_runtime_FastTalkerNativeBridge_nativeLoadModel(
    JNIEnv* env, jobject, jstring gguf_path_j, jint max_ctx_j, jint n_threads_j) {
  const std::string gguf_path = jstr_to_cpp(env, gguf_path_j);
  try {
    if (gguf_path.empty() || !fs::is_regular_file(gguf_path)) {
      throw std::runtime_error("fast talker GGUF file not found: " + gguf_path);
    }
    ensure_llama_backend_init();

    const auto t0 = std::chrono::steady_clock::now();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    llama_model* model = llama_model_load_from_file(gguf_path.c_str(), mparams);
    if (!model) {
      throw std::runtime_error("llama_model_load_from_file failed for " + gguf_path);
    }

    const int max_ctx = std::clamp(static_cast<int>(max_ctx_j), 512, 16384);
    const int n_threads = std::clamp(static_cast<int>(n_threads_j), 1, 8);
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(max_ctx);
    cparams.n_batch = 512;
    cparams.n_ubatch = 256;
    cparams.n_threads = n_threads;
    cparams.n_threads_batch = std::min(6, std::max(n_threads, 4));
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
      llama_model_free(model);
      throw std::runtime_error("llama_init_from_model failed");
    }

    auto tmpls = common_chat_templates_init(model, "");
    auto sess = std::make_shared<FastTalkerSession>();
    sess->model = model;
    sess->ctx = ctx;
    sess->templates = std::move(tmpls);
    sess->model_path = gguf_path;
    sess->max_ctx = max_ctx;
    sess->n_batch = static_cast<int>(cparams.n_batch);

    jlong handle = 0;
    {
      std::lock_guard<std::mutex> lock(g_sessions_mu);
      handle = g_next_handle++;
      g_sessions.emplace(handle, std::move(sess));
    }

    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    __android_log_print(
        ANDROID_LOG_INFO,
        kLogTag,
        "fast_talker_loaded handle=%lld load_ms=%.1f ctx=%d threads=%d file=%s",
        static_cast<long long>(handle),
        load_ms,
        max_ctx,
        n_threads,
        fs::path(gguf_path).filename().c_str());
    set_last_error("");
    return handle;
  } catch (const std::exception& e) {
    set_last_error(e.what());
    __android_log_print(ANDROID_LOG_ERROR, kLogTag, "fast_talker_load_failed error=%s", e.what());
    return 0;
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_atlas3d_inkling_mobile_runtime_FastTalkerNativeBridge_nativeDestroyModel(
    JNIEnv*, jobject, jlong handle) {
  std::shared_ptr<FastTalkerSession> sess;
  {
    std::lock_guard<std::mutex> lock(g_sessions_mu);
    auto it = g_sessions.find(handle);
    if (it == g_sessions.end()) return;
    sess = std::move(it->second);
    g_sessions.erase(it);
  }
  sess->closed.store(true);
  sess->cancel_flag.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_atlas3d_inkling_mobile_runtime_FastTalkerNativeBridge_nativeCancel(
    JNIEnv*, jobject, jlong handle) {
  if (auto sess = lookup_session(handle)) {
    sess->cancel_flag.store(true);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_atlas3d_inkling_mobile_runtime_FastTalkerNativeBridge_nativeResetKv(
    JNIEnv*, jobject, jlong handle) {
  auto sess = lookup_session(handle);
  if (!sess) return;
  std::lock_guard<std::mutex> op_lock(sess->op_mu);
  if (sess->closed.load() || !sess->ctx) return;
  llama_memory_clear(llama_get_memory(sess->ctx), true);
  sess->history_tokens.clear();
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_FastTalkerNativeBridge_nativeGenerateChatStreamingWithTools(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring messages_json_j,
    jstring tools_json_j,
    jboolean enable_thinking_j,
    jint reasoning_budget_tokens_j,
    jint max_new_tokens_j,
    jfloat temperature_j,
    jobject callback) {
  auto sess = lookup_session(handle);
  if (!sess || !sess->ctx || !sess->model) {
    set_last_error("invalid fast talker session handle");
    return cpp_to_jstr(env, R"({"error":"invalid fast talker session handle","generated_tokens":0,"finish_reason":"error","tool_calls":[]})");
  }

  const std::string messages_str = jstr_to_cpp(env, messages_json_j);
  const std::string tools_str = jstr_to_cpp(env, tools_json_j);
  const bool enable_thinking = (enable_thinking_j != JNI_FALSE);
  const int reasoning_budget_tokens = static_cast<int>(reasoning_budget_tokens_j);
  const int max_new_tokens = std::clamp(static_cast<int>(max_new_tokens_j), 1, 2048);
  const float temperature = static_cast<float>(temperature_j);

  std::lock_guard<std::mutex> op_lock(sess->op_mu);
  sess->cancel_flag.store(false);

  try {
    jmethodID on_delta_mid = nullptr;
    if (callback != nullptr) {
      jclass cb_cls = env->GetObjectClass(callback);
      if (cb_cls != nullptr) {
        jmethodID is_canceled = env->GetMethodID(cb_cls, "isCanceled", "()Z");
        if (!is_canceled) return nullptr;
        const bool canceled = env->CallBooleanMethod(callback, is_canceled) != JNI_FALSE;
        if (env->ExceptionCheck()) return nullptr;
        if (canceled) sess->cancel_flag.store(true);
        on_delta_mid = env->GetMethodID(cb_cls, "onDelta", "(Ljava/lang/String;Ljava/lang/String;D)Z");
        env->DeleteLocalRef(cb_cls);
      }
      if (on_delta_mid == nullptr) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        throw std::runtime_error("TokenStreamCallback.onDelta lookup failed");
      }
    }
    if (sess->closed.load() || sess->cancel_flag.load()) {
      return cpp_to_jstr(env, R"({"finish_reason":"canceled","generated_tokens":0,"tool_calls":[],"error":""})");
    }

    const llama_vocab* vocab = llama_model_get_vocab(sess->model);
    common_chat_templates_inputs inputs;
    inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages_str));
    if (!tools_str.empty()) {
      const common_json tj = common_json::parse(tools_str);
      if (tj.is_array() && !tj.empty()) {
        inputs.tools = common_chat_tools_parse_oaicompat(tj);
        inputs.tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
      }
    }
    inputs.use_jinja = true;
    inputs.add_generation_prompt = true;
    inputs.enable_thinking = enable_thinking;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;

    common_chat_session chat_sess(sess->templates.get(), vocab, inputs);
    const std::string prompt_text = chat_sess.prompt().str();
    std::vector<llama_token> prompt_tokens = common_tokenize(vocab, prompt_text, /*add_special=*/true, /*parse_special=*/true);
    if (prompt_tokens.empty()) {
      throw std::runtime_error("fast talker rendered empty prompt");
    }
    if (static_cast<int>(prompt_tokens.size()) >= sess->max_ctx - 8) {
      throw std::runtime_error("fast talker prompt exceeds context window");
    }

    // Attempt safe KV/recurrent prefix reuse; clear cleanly if hybrid DeltaNet cannot truncate.
    int reused = 0;
    {
      const std::size_t lim = std::min(sess->history_tokens.size(), prompt_tokens.size());
      std::size_t common = 0;
      while (common < lim && sess->history_tokens[common] == prompt_tokens[common]) {
        ++common;
      }
      // Keep at least 1 token to evaluate so logits are produced for the final prompt position.
      if (common == prompt_tokens.size() && common > 0) {
        --common;
      }
      llama_memory_t mem = llama_get_memory(sess->ctx);
      if (common > 0 && llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(common), -1)) {
        reused = static_cast<int>(common);
        sess->history_tokens.resize(common);
      } else {
        llama_memory_clear(mem, true);
        sess->history_tokens.clear();
        reused = 0;
      }
    }

    const auto t_prefill0 = std::chrono::steady_clock::now();
    bool canceled = sess->cancel_flag.load(std::memory_order_relaxed);
    const int total_prompt = static_cast<int>(prompt_tokens.size());
    for (int off = reused; off < total_prompt && !canceled; off += sess->n_batch) {
      if (sess->cancel_flag.load(std::memory_order_relaxed)) {
        canceled = true;
        break;
      }
      const int n = std::min(sess->n_batch, total_prompt - off);
      llama_batch batch = llama_batch_get_one(prompt_tokens.data() + off, n);
      if (llama_decode(sess->ctx, batch) != 0) {
        throw std::runtime_error("llama_decode failed during prefill");
      }
    }
    const auto t_prefill1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();

    if (canceled) {
      llama_memory_clear(llama_get_memory(sess->ctx), true);
      sess->history_tokens.clear();
      return cpp_to_jstr(env, R"({"finish_reason":"canceled","generated_tokens":0,"tool_calls":[],"error":""})");
    }

    sess->history_tokens = prompt_tokens;

    common_params_sampling sparams;
    sparams.seed = (temperature > 0.0f)
                       ? static_cast<uint32_t>(
                             std::chrono::steady_clock::now().time_since_epoch().count() & 0xffffffffu)
                       : 42u;
    sparams.temp = temperature;
    sparams.top_k = 20;
    sparams.top_p = 0.85f;
    sparams.min_p = 0.05f;
    // Qwen3.5-0.8B collapses into verbatim repetition loops without repeat/presence/DRY penalties.
    sparams.penalty_last_n = 128;
    sparams.penalty_repeat = 1.08f;
    sparams.penalty_freq = 0.0f;
    sparams.penalty_present = 0.45f;
    sparams.dry_multiplier = 0.6f;
    sparams.dry_base = 1.75f;
    sparams.dry_allowed_length = 4;
    sparams.dry_penalty_last_n = 256;
    sparams.no_perf = true;
    chat_sess.apply_sampling(sparams);
    if (enable_thinking && !chat_sess.thinking_end_tags().empty() && reasoning_budget_tokens >= 0) {
      sparams.reasoning_budget_tokens = reasoning_budget_tokens;
      if (!chat_sess.thinking_start_tag().empty()) {
        sparams.reasoning_budget_start = common_tokenize(vocab, chat_sess.thinking_start_tag(), false, true);
      }
      sparams.reasoning_budget_end.clear();
      for (const auto& tag : chat_sess.thinking_end_tags()) {
        if (!tag.empty()) {
          sparams.reasoning_budget_end.push_back(common_tokenize(vocab, tag, false, true));
        }
      }
      if (!sparams.reasoning_budget_end.empty()) {
        sparams.reasoning_budget_forced = sparams.reasoning_budget_end.front();
      }
    }
    std::unique_ptr<common_sampler, decltype(&common_sampler_free)> gsmpl(
        common_sampler_init(sess->model, sparams), &common_sampler_free);
    if (!gsmpl) {
      throw std::runtime_error("common_sampler_init failed");
    }

    auto deliver_delta = [&](const std::string& reason, const std::string& content, double live_tps) -> bool {
      if (!callback || !on_delta_mid) return true;
      if (reason.empty() && content.empty()) return true;
      jstring jr = cpp_to_jstr(env, reason);
      jstring jc = cpp_to_jstr(env, content);
      const jboolean keep = env->CallBooleanMethod(callback, on_delta_mid, jr, jc, static_cast<jdouble>(live_tps));
      if (jr) env->DeleteLocalRef(jr);
      if (jc) env->DeleteLocalRef(jc);
      if (env->ExceptionCheck()) {
        env->ExceptionClear();
        return false;
      }
      return (keep != JNI_FALSE) && !sess->cancel_flag.load(std::memory_order_relaxed);
    };

    const auto& extra_stops = chat_sess.additional_stops();
    const int max_gen = std::min(max_new_tokens, sess->max_ctx - total_prompt - 1);
    int generated = 0;
    bool hit_stop = false;
    bool hit_repetition_loop = false;
    int repetition_period = 0;
    bool announced_tool = false;
    std::string raw_generated;
    std::vector<llama_token> gen_tokens;
    gen_tokens.reserve(static_cast<std::size_t>(std::max(0, max_gen)));
    common_chat_msg prev_msg;
    prev_msg.role = "assistant";

    const auto t_dec0 = std::chrono::steady_clock::now();
    for (int step = 0; step < max_gen; ++step) {
      if (sess->cancel_flag.load(std::memory_order_relaxed)) {
        canceled = true;
        break;
      }
      llama_token tok = common_sampler_sample(gsmpl.get(), sess->ctx, -1);
      common_sampler_accept(gsmpl.get(), tok, true);
      if (llama_vocab_is_eog(vocab, tok)) {
        hit_stop = true;
        break;
      }
      ++generated;
      sess->history_tokens.push_back(tok);
      gen_tokens.push_back(tok);

      const std::string piece = common_token_to_piece(vocab, tok, /*special=*/true);
      raw_generated += piece;

      common_chat_input chunk;
      chunk.append(piece, tok);
      const common_chat_msg& cur_msg = chat_sess.feed(chunk);
      const auto diffs = common_chat_msg_diff::compute_diffs(prev_msg, cur_msg);
      prev_msg = cur_msg;

      const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
      const double live_tps = (dec_s > 1e-6) ? (static_cast<double>(generated) / dec_s) : 0.0;

      for (const auto& d : diffs) {
        std::string reason = d.reasoning_content_delta;
        if (reason.empty() && d.content_delta.empty() && d.tool_call_index != std::string::npos && !announced_tool) {
          announced_tool = true;
          const std::string tname = d.tool_call_delta.name.empty() ? std::string("tool") : d.tool_call_delta.name;
          reason = "Calling " + tname + "...";
        }
        if (!deliver_delta(reason, d.content_delta, live_tps)) {
          canceled = true;
          break;
        }
      }
      if (canceled) break;
      if (ends_with_any(raw_generated, extra_stops)) {
        hit_stop = true;
        break;
      }
      if (generated >= 15) {
        repetition_period = detect_token_repetition_period(gen_tokens);
        if (repetition_period > 0) {
          hit_repetition_loop = true;
          __android_log_print(
              ANDROID_LOG_WARN,
              kLogTag,
              "fast_gen_repetition_loop period=%d gen=%d",
              repetition_period,
              generated);
          break;
        }
      }

      if (step + 1 < max_gen) {
        llama_batch next_b = llama_batch_get_one(&tok, 1);
        if (llama_decode(sess->ctx, next_b) != 0) {
          throw std::runtime_error("llama_decode failed during decode");
        }
      }
    }
    const auto t_dec1 = std::chrono::steady_clock::now();
    gsmpl.reset();
    if (hit_repetition_loop) {
      llama_memory_clear(llama_get_memory(sess->ctx), true);
      sess->history_tokens.clear();
    }

    const double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const double decode_tok_s = (decode_ms > 0.001) ? (static_cast<double>(generated) * 1000.0 / decode_ms) : 0.0;

    common_chat_msg final_msg = chat_sess.finish();
    if (!canceled && !hit_repetition_loop) {
      const auto tail_diffs = common_chat_msg_diff::compute_diffs(prev_msg, final_msg);
      for (const auto& d : tail_diffs) {
        if (!deliver_delta(d.reasoning_content_delta, d.content_delta, decode_tok_s)) {
          canceled = true;
          break;
        }
      }
    }

    const std::string finish_reason = canceled
                                          ? "canceled"
                                          : (hit_repetition_loop
                                                 ? "repetition_loop"
                                                 : (!final_msg.tool_calls.empty()
                                                        ? "tool_calls"
                                                        : (hit_stop ? "stop" : "length")));

    common_json tc_arr = common_json::array();
    int tc_idx = 0;
    for (const auto& tc : final_msg.tool_calls) {
      common_json item = common_json::object();
      item["id"] = tc.id.empty() ? ("ft_call_" + std::to_string(++tc_idx)) : tc.id;
      item["name"] = tc.name;
      item["arguments"] = tc.arguments.empty() ? "{}" : tc.arguments;
      tc_arr.push_back(item);
    }

    common_json out = common_json::object();
    out["prompt_tokens"] = total_prompt;
    out["reused_kv_tokens"] = reused;
    out["generated_tokens"] = generated;
    out["prefill_ms"] = prefill_ms;
    out["decode_ms"] = decode_ms;
    out["decode_tok_s"] = decode_tok_s;
    out["kv_cursor_pos"] = static_cast<int>(sess->history_tokens.size());
    out["backend"] = "llama-kleidiai";
    out["device"] = "ARM64 KleidiAI";
    out["finish_reason"] = finish_reason;
    out["tool_calls"] = tc_arr;
    out["checkpoint_saved"] = false;
    out["error"] = "";

    __android_log_print(
        ANDROID_LOG_INFO,
        kLogTag,
        "fast_gen_done prompt=%d reused=%d gen=%d prefill_ms=%.1f decode_ms=%.1f decode_tok_s=%.2f tools=%zu tool_calls=%zu finish=%s",
        total_prompt,
        reused,
        generated,
        prefill_ms,
        decode_ms,
        decode_tok_s,
        inputs.tools.size(),
        final_msg.tool_calls.size(),
        finish_reason.c_str());

    set_last_error("");
    return cpp_to_jstr(env, out.dump_safe());
  } catch (const std::exception& e) {
    set_last_error(e.what());
    __android_log_print(ANDROID_LOG_ERROR, kLogTag, "fast_gen_error=%s", e.what());
    common_json err = common_json::object();
    err["prompt_tokens"] = 0;
    err["reused_kv_tokens"] = 0;
    err["generated_tokens"] = 0;
    err["prefill_ms"] = 0.0;
    err["decode_ms"] = 0.0;
    err["decode_tok_s"] = 0.0;
    err["backend"] = "llama-kleidiai";
    err["device"] = "ARM64 KleidiAI";
    err["finish_reason"] = "error";
    err["tool_calls"] = common_json::array();
    err["checkpoint_saved"] = false;
    err["error"] = std::string(e.what());
    return cpp_to_jstr(env, err.dump_safe());
  }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_FastTalkerNativeBridge_nativeScoreOptionLogits(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring messages_json_j,
    jstring option_labels_json_j) {
  auto sess = lookup_session(handle);
  if (!sess || !sess->ctx || !sess->model) {
    set_last_error("invalid fast talker session handle");
    return cpp_to_jstr(env, R"({"ok":false,"error":"invalid fast talker session handle"})");
  }
  const std::string messages_str = jstr_to_cpp(env, messages_json_j);
  const std::string labels_str = jstr_to_cpp(env, option_labels_json_j);

  std::lock_guard<std::mutex> op_lock(sess->op_mu);
  try {
    const llama_vocab* vocab = llama_model_get_vocab(sess->model);
    const common_json lbl_json = common_json::parse(labels_str);
    if (!lbl_json.is_array() || lbl_json.size() < 2) {
      throw std::runtime_error("option_labels_json must be a JSON array with >= 2 labels");
    }
    std::vector<std::string> option_labels;
    std::vector<llama_token> option_ids;
    for (const auto& item : lbl_json) {
      const std::string lbl = item.get<std::string>();
      const std::vector<llama_token> toks = common_tokenize(vocab, lbl, /*add_special=*/false, /*parse_special=*/false);
      if (toks.size() != 1) {
        throw std::runtime_error("Option label '" + lbl + "' is not a single token (fail-closed, zero floor imputation)");
      }
      option_labels.push_back(lbl);
      option_ids.push_back(toks[0]);
    }

    common_chat_templates_inputs inputs;
    inputs.messages = common_chat_msgs_parse_oaicompat(common_json::parse(messages_str));
    inputs.use_jinja = true;
    inputs.add_generation_prompt = true;
    inputs.enable_thinking = false;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;

    common_chat_session chat_sess(sess->templates.get(), vocab, inputs);
    const std::string prompt_text = chat_sess.prompt().str();
    std::vector<llama_token> prompt_tokens = common_tokenize(vocab, prompt_text, /*add_special=*/true, /*parse_special=*/true);
    if (prompt_tokens.empty() || static_cast<int>(prompt_tokens.size()) >= sess->max_ctx - 4) {
      throw std::runtime_error("invalid or overlong prompt for single-pass decision scoring");
    }

    llama_memory_clear(llama_get_memory(sess->ctx), true);
    sess->history_tokens.clear();

    const auto t0 = std::chrono::steady_clock::now();
    const int n_tok = static_cast<int>(prompt_tokens.size());
    for (int off = 0; off < n_tok; off += sess->n_batch) {
      const int chunk = std::min(sess->n_batch, n_tok - off);
      llama_batch batch = llama_batch_get_one(prompt_tokens.data() + off, chunk);
      if (llama_decode(sess->ctx, batch) != 0) {
        throw std::runtime_error("llama_decode failed during single-pass option scoring");
      }
    }
    const float* logits = llama_get_logits_ith(sess->ctx, -1);
    if (!logits) throw std::runtime_error("llama_get_logits_ith returned null");
    const auto t1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::vector<double> raw_logits(option_ids.size());
    double max_l = -1e300;
    for (std::size_t i = 0; i < option_ids.size(); ++i) {
      const double v = static_cast<double>(logits[option_ids[i]]);
      if (!std::isfinite(v)) throw std::runtime_error("non-finite logit encountered");
      raw_logits[i] = v;
      if (v > max_l) max_l = v;
    }
    double sum_exp = 0.0;
    std::vector<double> probs(option_ids.size());
    for (std::size_t i = 0; i < option_ids.size(); ++i) {
      probs[i] = std::exp(raw_logits[i] - max_l);
      sum_exp += probs[i];
    }
    for (double& p : probs) p /= sum_exp;

    common_json out = common_json::object();
    out["ok"] = true;
    out["backend"] = "llama-kleidiai-native-jni";
    out["method"] = "single_pass_option_logits";
    out["floor_imputation_used"] = false;
    out["num_prefill_calls"] = 1;
    out["prompt_tokens"] = n_tok;
    out["prefill_ms"] = prefill_ms;
    common_json j_lbls = common_json::array();
    common_json j_ids = common_json::array();
    common_json j_logits = common_json::array();
    common_json j_probs = common_json::array();
    for (std::size_t i = 0; i < option_ids.size(); ++i) {
      j_lbls.push_back(option_labels[i]);
      j_ids.push_back(static_cast<int>(option_ids[i]));
      j_logits.push_back(raw_logits[i]);
      j_probs.push_back(probs[i]);
    }
    out["option_labels"] = j_lbls;
    out["option_token_ids"] = j_ids;
    out["raw_logits"] = j_logits;
    out["option_probs"] = j_probs;
    out["error"] = "";
    set_last_error("");
    return cpp_to_jstr(env, out.dump_safe());
  } catch (const std::exception& e) {
    set_last_error(e.what());
    common_json err = common_json::object();
    err["ok"] = false;
    err["error"] = std::string(e.what());
    return cpp_to_jstr(env, err.dump_safe());
  }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_FastTalkerNativeBridge_nativeGetLastError(
    JNIEnv* env, jobject) {
  return cpp_to_jstr(env, get_last_error());
}
