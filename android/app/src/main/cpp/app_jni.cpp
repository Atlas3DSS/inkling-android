#include "inkling/probe.h"
#include "inkling/sha256.h"
#include "core/exl3_checkpoint.h"
#include "portable/portable_model.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <android/log.h>
#include <fcntl.h>
#include <jni.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/fsverity.h>
#endif

namespace fs = std::filesystem;

namespace {

std::mutex g_error_mu;
std::string g_last_error;

void set_last_error(const std::string& msg) {
  std::lock_guard<std::mutex> lock(g_error_mu);
  g_last_error = msg;
}

std::string get_last_error() {
  std::lock_guard<std::mutex> lock(g_error_mu);
  return g_last_error;
}

std::string jstr_to_cpp(JNIEnv* env, jstring s) {
  if (!s) return "";
  const jsize size = env->GetStringLength(s);
  std::vector<jchar> chars(size);
  if (size) env->GetStringRegion(s, 0, size, chars.data());
  std::string out;
  for (jsize i = 0; i < size; ++i) {
    int cp = chars[i];
    if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < size &&
        chars[i + 1] >= 0xdc00 && chars[i + 1] <= 0xdfff) {
      cp = 0x10000 + ((cp - 0xd800) << 10) + (chars[++i] - 0xdc00);
    } else if (cp >= 0xd800 && cp <= 0xdfff) {
      cp = 0xfffd;
    }
    ingine::text::unicode::append_utf8(out, cp);
  }
  return out;
}

jstring java_string(JNIEnv* env, const std::string& text) {
  // Model and JSON strings use standard UTF-8. JNI's NewStringUTF uses modified UTF-8.
  const std::string valid = ingine::text::unicode::utf8_lossy(text);
  std::vector<jchar> chars;
  chars.reserve(valid.size());
  for (std::size_t pos = 0; pos < valid.size();) {
    const auto cp = ingine::text::unicode::utf8_codepoint_at(valid, pos, "JNI text");
    pos += cp.length;
    if (cp.value <= 0xffff) {
      chars.push_back(static_cast<jchar>(cp.value));
    } else {
      const int value = cp.value - 0x10000;
      chars.push_back(static_cast<jchar>(0xd800 + (value >> 10)));
      chars.push_back(static_cast<jchar>(0xdc00 + (value & 0x3ff)));
    }
  }
  const jchar empty = 0;
  return env->NewString(chars.empty() ? &empty : chars.data(), static_cast<jsize>(chars.size()));
}

struct PortableSessionHandle {
  std::unique_ptr<ingine::portable::PortableEngine> engine;
  ingine::portable::PortableState state;
  std::atomic<bool> cancel_flag{false};
  std::atomic<bool> closed{false};
  std::mutex op_mu;
};

std::mutex g_sessions_mu;
std::unordered_map<jlong, std::shared_ptr<PortableSessionHandle>> g_live_sessions;
jlong g_next_session_id = 1;

std::shared_ptr<PortableSessionHandle> lookup_live_session(jlong handle) {
  std::lock_guard<std::mutex> lock(g_sessions_mu);
  auto it = g_live_sessions.find(handle);
  return it == g_live_sessions.end() ? nullptr : it->second;
}

const char* kv_format_name(ingine::portable::PortableKvFormat f) {
  switch (f) {
    case ingine::portable::PortableKvFormat::Act: return "act";
    case ingine::portable::PortableKvFormat::Fp8: return "fp8";
    case ingine::portable::PortableKvFormat::Q4_0: return "q4_0";
  }
  return "fp8";
}

ingine::portable::PortableKvFormat parse_kv_format_int(jint fmt) {
  switch (fmt) {
    case 0: return ingine::portable::PortableKvFormat::Act;
    case 2: return ingine::portable::PortableKvFormat::Q4_0;
    case 1:
    default: return ingine::portable::PortableKvFormat::Fp8;
  }
}

nlohmann::json build_inspect_error(const std::string& model_dir, const std::string& err) {
  set_last_error(err);
  return {
      {"valid", false},
      {"error", err},
      {"model_dir", model_dir},
      {"total_weight_bytes", 0},
      {"exl3_layers", 0},
  };
}

std::string bytes_to_hex(const std::uint8_t* data, std::size_t n) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(n * 2u, '0');
  for (std::size_t i = 0; i < n; ++i) {
    out[2 * i] = kHex[(data[i] >> 4) & 0xfu];
    out[2 * i + 1] = kHex[data[i] & 0xfu];
  }
  return out;
}

nlohmann::json measure_or_enable_fsverity_impl(const std::string& path, bool allow_enable) {
  nlohmann::json out = {
      {"supported", false},
      {"verified", false},
      {"immutable", false},
      {"dev", 0},
      {"ino", 0},
      {"size", 0},
      {"fsverity_sha256", ""},
      {"error", ""},
  };
#if defined(__linux__) && defined(FS_IOC_MEASURE_VERITY) && defined(FS_IOC_ENABLE_VERITY)
  if (path.empty()) {
    out["error"] = "empty path";
    return out;
  }
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    out["error"] = std::string("open failed: ") + std::strerror(errno);
    return out;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    const int e = errno;
    ::close(fd);
    out["error"] = std::string("fstat failed or non-regular file: ") + std::strerror(e);
    return out;
  }
  out["dev"] = static_cast<std::uint64_t>(st.st_dev);
  out["ino"] = static_cast<std::uint64_t>(st.st_ino);
  out["size"] = static_cast<std::uint64_t>(st.st_size);

  auto measure_once = [&](std::string& hex_out, int& err_out) -> bool {
    std::vector<std::uint8_t> buf(sizeof(struct fsverity_digest) + 64u, 0u);
    auto* d = reinterpret_cast<struct fsverity_digest*>(buf.data());
    d->digest_size = 64u;
    if (::ioctl(fd, FS_IOC_MEASURE_VERITY, d) == 0) {
      if (d->digest_algorithm == FS_VERITY_HASH_ALG_SHA256 && d->digest_size == 32u) {
        hex_out = bytes_to_hex(d->digest, 32u);
        err_out = 0;
        return true;
      }
      err_out = EINVAL;
      return false;
    }
    err_out = errno;
    return false;
  };

  std::string digest_hex;
  int m_err = 0;
  bool ok = measure_once(digest_hex, m_err);
  if (!ok && allow_enable && m_err == ENODATA) {
    struct fsverity_enable_arg arg{};
    arg.version = 1u;
    arg.hash_algorithm = FS_VERITY_HASH_ALG_SHA256;
    arg.block_size = 4096u;
    if (::ioctl(fd, FS_IOC_ENABLE_VERITY, &arg) == 0) {
      ok = measure_once(digest_hex, m_err);
    } else {
      m_err = errno;
    }
  }
  ::close(fd);

  if (!ok) {
    out["error"] = std::string("fs-verity unavailable/unverified: ") + std::strerror(m_err);
    return out;
  }

  // Confirm kernel-enforced immutability: O_WRONLY must fail on a verity-protected file.
  const int wfd = ::open(path.c_str(), O_WRONLY | O_CLOEXEC);
  if (wfd >= 0) {
    ::close(wfd);
    out["supported"] = true;
    out["verified"] = false;
    out["immutable"] = false;
    out["error"] = "file remained writable after fs-verity check";
    return out;
  }
  out["supported"] = true;
  out["verified"] = true;
  out["immutable"] = true;
  out["fsverity_sha256"] = digest_hex;
  return out;
#else
  (void)path;
  (void)allow_enable;
  out["error"] = "fs-verity headers unavailable";
  return out;
#endif
}

jlong create_session_impl(
    JNIEnv* env,
    const std::string& model_dir_str,
    jint max_ctx,
    jint expert_cache_mb,
    jboolean kv_last_full,
    jint kv_format,
    const std::string& verified_pkg_sha256_hex,
    jobject progress_cb) {
  try {
    jmethodID on_progress_mid = nullptr;
    if (progress_cb != nullptr) {
      jclass cb_cls = env->GetObjectClass(progress_cb);
      if (cb_cls != nullptr) {
        on_progress_mid = env->GetMethodID(cb_cls, "onProgress", "(Ljava/lang/String;JJ)V");
        env->DeleteLocalRef(cb_cls);
      }
      if (on_progress_mid == nullptr && env->ExceptionCheck()) {
        env->ExceptionClear();
      }
    }

    ingine::portable::PortableConfig cfg;
    cfg.max_ctx = std::clamp(static_cast<int>(max_ctx), 128, 32768);
    cfg.expert_cache_mb = static_cast<std::size_t>(std::clamp(static_cast<int>(expert_cache_mb), 32, 6144));
    cfg.kv_last_full = (kv_last_full != JNI_FALSE);
    cfg.kv_format = parse_kv_format_int(kv_format);
    cfg.verified_package_sha256_hex = verified_pkg_sha256_hex;
    if (progress_cb != nullptr && on_progress_mid != nullptr) {
      cfg.load_progress_cb = [env, progress_cb, on_progress_mid](
                                 const char* stage, std::uint64_t done, std::uint64_t total) {
        jstring jstage = env->NewStringUTF(stage ? stage : "");
        env->CallVoidMethod(
            progress_cb, on_progress_mid, jstage, static_cast<jlong>(done), static_cast<jlong>(total));
        if (jstage != nullptr) env->DeleteLocalRef(jstage);
        if (env->ExceptionCheck()) env->ExceptionClear();
      };
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto engine = ingine::portable::PortableEngine::load(fs::path(model_dir_str), cfg);
    ingine::portable::PortableState state = engine->make_state(cfg.max_ctx);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    __android_log_print(
        ANDROID_LOG_INFO,
        "InklingNative",
        "session_loaded backend=%s device=%s load_ms=%.1f expert_cache_mb=%zu dense_q4=%d fast_receipt=%d pkg_sha256=%.12s",
        engine->backend_name().c_str(),
        engine->device_name().c_str(),
        load_ms,
        engine->config().expert_cache_mb,
        engine->producer_identity(state).dense_fp8 ? 0 : 1,
        verified_pkg_sha256_hex.size() == 64u ? 1 : 0,
        engine->package_sha256_hex().c_str());

    auto session = std::make_shared<PortableSessionHandle>();
    session->engine = std::move(engine);
    session->state = std::move(state);
    jlong handle;
    {
      std::lock_guard<std::mutex> lock(g_sessions_mu);
      if (g_next_session_id == std::numeric_limits<jlong>::max()) {
        throw std::overflow_error("native session ID exhausted");
      }
      handle = g_next_session_id++;
      g_live_sessions.emplace(handle, std::move(session));
    }
    set_last_error("");
    return handle;
  } catch (const std::exception& e) {
    set_last_error(e.what());
    __android_log_print(ANDROID_LOG_ERROR, "InklingNative", "session_load_failed error=%s", e.what());
    return 0;
  }
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeProbeDeviceJson(
    JNIEnv* env, jobject, jstring work_dir, jint ufs_mb) {
  inkling::ProbeOptions opts;
  opts.work_dir = jstr_to_cpp(env, work_dir);
  opts.ufs_mb = ufs_mb > 0 ? static_cast<std::uint32_t>(ufs_mb) : 4u;
  opts.probe_vulkan = true;
  const std::string json = inkling::run_device_probe_json(opts);
  return java_string(env, json);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeSha256FileHex(
    JNIEnv* env, jobject, jstring path) {
  const std::string p = jstr_to_cpp(env, path);
  if (p.empty()) return env->NewStringUTF("");
  const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return env->NewStringUTF("");
  std::uint64_t fsz = 0;
  inkling::Sha256Digest digest{};
  std::string err;
  const bool ok = inkling::sha256_fd(fd, &fsz, &digest, &err);
  ::close(fd);
  if (!ok) return env->NewStringUTF("");
  const std::string hex = inkling::digest_to_hex(digest);
  return env->NewStringUTF(hex.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeInspectModelDirJson(
    JNIEnv* env, jobject, jstring model_dir_j) {
  const std::string model_dir_str = jstr_to_cpp(env, model_dir_j);
  try {
    if (model_dir_str.empty()) {
      return java_string(env, build_inspect_error(model_dir_str, "empty model_dir").dump());
    }
    const fs::path dir(model_dir_str);
    if (!fs::is_directory(dir)) {
      return java_string(env, build_inspect_error(model_dir_str, "model_dir does not exist").dump());
    }
    static const char* kRequired[] = {
        "config.json",
        "hf_quant_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "chat_template.jinja",
    };
    for (const char* req : kRequired) {
      const fs::path p = dir / req;
      if (!fs::is_regular_file(p) || fs::file_size(p) < 16u) {
        return java_string(env,
            build_inspect_error(model_dir_str, std::string("missing or invalid required file: ") + req).dump());
      }
    }

    {
      std::ifstream cin(dir / "config.json", std::ios::binary);
      const nlohmann::json jcfg = nlohmann::json::parse(cin);
      const nlohmann::json& tcfg = jcfg.contains("text_config") ? jcfg.at("text_config") : jcfg;
      if (tcfg.at("hidden_size").get<int>() != ingine::model::HIDDEN ||
          tcfg.at("intermediate_size").get<int>() != ingine::model::INTER ||
          tcfg.at("num_hidden_layers").get<int>() != ingine::model::LAYERS ||
          tcfg.at("n_routed_experts").get<int>() != ingine::model::EXPERTS) {
        return java_string(env,
            build_inspect_error(model_dir_str, "config.json dimensions do not match Inkling-2-Mini").dump());
      }
    }

    const ingine::model::Exl3CheckpointSummary summary = ingine::model::inspect_exl3_checkpoint_dir(dir);
    if (summary.num_layers != ingine::model::LAYERS || summary.hidden_size != ingine::model::HIDDEN ||
        summary.inter_size != ingine::model::INTER || summary.num_experts != ingine::model::EXPERTS) {
      return java_string(env,
          build_inspect_error(model_dir_str, "checkpoint architecture mismatch").dump());
    }
    const int exl3_tensors = summary.exl3_2_count + summary.exl3_3_count;
    if (exl3_tensors < ingine::model::LAYERS * 2 || summary.total_payload_bytes == 0u) {
      return java_string(env,
          build_inspect_error(model_dir_str, "checkpoint missing expected EXL3 layers or payload").dump());
    }

    set_last_error("");
    nlohmann::json ok_json = {
        {"valid", true},
        {"error", ""},
        {"model_dir", model_dir_str},
        {"model_type", summary.model_type},
        {"num_layers", summary.num_layers},
        {"num_experts", summary.num_experts},
        {"exl3_layers", summary.num_layers},
        {"exl3_2_count", summary.exl3_2_count},
        {"exl3_3_count", summary.exl3_3_count},
        {"fp8_row_count", summary.fp8_row_count},
        {"q4_0_count", summary.q4_0_count},
        {"dense_core_bytes", summary.dense_core_bytes},
        {"moe_experts_bytes", summary.moe_experts_bytes},
        {"total_weight_bytes", summary.total_payload_bytes},
        {"max_single_expert_bytes", summary.max_single_expert_bytes},
    };
    return java_string(env, ok_json.dump());
  } catch (const std::exception& e) {
    return java_string(env, build_inspect_error(model_dir_str, e.what()).dump());
  }
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeCreateSession(
    JNIEnv* env,
    jobject,
    jstring model_dir_j,
    jint max_ctx,
    jint expert_cache_mb,
    jboolean kv_last_full,
    jint kv_format) {
  return create_session_impl(
      env, jstr_to_cpp(env, model_dir_j), max_ctx, expert_cache_mb, kv_last_full, kv_format, "", nullptr);
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeCreateSessionWithOptions(
    JNIEnv* env,
    jobject,
    jstring model_dir_j,
    jint max_ctx,
    jint expert_cache_mb,
    jboolean kv_last_full,
    jint kv_format,
    jstring verified_pkg_sha256_j,
    jobject progress_cb) {
  return create_session_impl(
      env,
      jstr_to_cpp(env, model_dir_j),
      max_ctx,
      expert_cache_mb,
      kv_last_full,
      kv_format,
      jstr_to_cpp(env, verified_pkg_sha256_j),
      progress_cb);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeGetSessionPackageSha256(
    JNIEnv* env, jobject, jlong handle) {
  auto session = lookup_live_session(handle);
  if (!session || !session->engine) return env->NewStringUTF("");
  return java_string(env, session->engine->package_sha256_hex());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeMeasureFsVerityJson(
    JNIEnv* env, jobject, jstring path_j) {
  return java_string(env, measure_or_enable_fsverity_impl(jstr_to_cpp(env, path_j), false).dump());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeEnableAndMeasureFsVerityJson(
    JNIEnv* env, jobject, jstring path_j) {
  return java_string(env, measure_or_enable_fsverity_impl(jstr_to_cpp(env, path_j), true).dump());
}

extern "C" JNIEXPORT void JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeDestroySession(
    JNIEnv*, jobject, jlong handle) {
  std::shared_ptr<PortableSessionHandle> session;
  {
    std::lock_guard<std::mutex> lock(g_sessions_mu);
    auto it = g_live_sessions.find(handle);
    if (it == g_live_sessions.end()) return;
    session = std::move(it->second);
    g_live_sessions.erase(it);
  }
  session->closed.store(true);
  session->cancel_flag.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeCancelGeneration(
    JNIEnv*, jobject, jlong handle) {
  if (auto session = lookup_live_session(handle)) session->cancel_flag.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeResetConversation(
    JNIEnv*, jobject, jlong handle) {
  auto session = lookup_live_session(handle);
  if (!session) return;
  std::lock_guard<std::mutex> op_lock(session->op_mu);
  if (!session->closed.load()) session->state.reset();
}

jstring generate_chat_streaming_impl(
    JNIEnv* env,
    jlong handle,
    const std::string& messages_str,
    const std::string& tools_str,
    const std::string& thinking_str,
    jint max_new_tokens,
    jfloat temperature,
    const std::string& ckpt_str,
    jobject callback) {
  auto session = lookup_live_session(handle);
  if (!session) {
    set_last_error("invalid session handle");
    nlohmann::json err = {{"error", "invalid session handle"}, {"generated_tokens", 0}, {"checkpoint_saved", false}};
    return java_string(env, err.dump());
  }

  std::lock_guard<std::mutex> op_lock(session->op_mu);
  session->cancel_flag.store(false);

  try {
    const nlohmann::ordered_json messages = nlohmann::ordered_json::parse(messages_str);
    nlohmann::ordered_json tools_json = nullptr;
    const nlohmann::ordered_json* tools_ptr = nullptr;
    if (!tools_str.empty()) {
      tools_json = nlohmann::ordered_json::parse(tools_str);
      if (tools_json.is_array() && !tools_json.empty()) {
        tools_ptr = &tools_json;
      }
    }
    jmethodID on_delta_mid = nullptr;
    if (callback != nullptr) {
      jclass cb_cls = env->GetObjectClass(callback);
      if (cb_cls != nullptr) {
        jmethodID is_canceled = env->GetMethodID(cb_cls, "isCanceled", "()Z");
        if (!is_canceled) return nullptr;
        const bool canceled = env->CallBooleanMethod(callback, is_canceled) != JNI_FALSE;
        if (env->ExceptionCheck()) return nullptr;
        if (canceled) session->cancel_flag.store(true);
        on_delta_mid = env->GetMethodID(cb_cls, "onDelta", "(Ljava/lang/String;Ljava/lang/String;D)Z");
        env->DeleteLocalRef(cb_cls);
      }
      if (on_delta_mid == nullptr) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        throw std::runtime_error("TokenStreamCallback.onDelta method lookup failed");
      }
    }
    if (session->closed.load() || session->cancel_flag.load()) {
      return env->NewStringUTF(R"({"finish_reason":"canceled","checkpoint_saved":false,"generated_tokens":0})");
    }

    ingine::portable::PortableSampling sampling;
    sampling.temperature = static_cast<float>(temperature);
    if (sampling.temperature > 0.0f) {
      sampling.top_k = 40;
      sampling.top_p = 0.95f;
    }

    const int eff_max_tokens = std::clamp(static_cast<int>(max_new_tokens), 1, 4096);
    const fs::path ckpt_path = ckpt_str.empty() ? fs::path{} : fs::path(ckpt_str);

    const auto stats = session->engine->generate_chat(
        session->state,
        messages,
        thinking_str.empty() ? std::string("none") : thinking_str,
        eff_max_tokens,
        sampling,
        [&](const ingine::text::Delta& d, double live_tok_s) -> bool {
          if (session->cancel_flag.load(std::memory_order_relaxed)) return false;
          if (!callback || !on_delta_mid) return true;
          std::string reason = d.reasoning_content;
          if (reason.empty() && d.content.empty()) {
            if (d.tool_call && d.tool_call->name && !d.tool_call->name->empty()) {
              reason = "Calling " + *d.tool_call->name + "...";
            } else {
              return true;
            }
          }

          jstring j_reason = java_string(env, reason);
          jstring j_content = java_string(env, d.content);
          const jboolean keep_going = env->CallBooleanMethod(
              callback, on_delta_mid, j_reason, j_content, static_cast<jdouble>(live_tok_s));
          if (j_reason != nullptr) env->DeleteLocalRef(j_reason);
          if (j_content != nullptr) env->DeleteLocalRef(j_content);
          if (env->ExceptionCheck()) {
            env->ExceptionClear();
            return false;
          }
          return (keep_going != JNI_FALSE) && !session->cancel_flag.load(std::memory_order_relaxed);
        },
        &session->cancel_flag,
        ckpt_path,
        tools_ptr);

    nlohmann::json tool_calls_json = nlohmann::json::array();
    for (const auto& tc : stats.tool_calls) {
      tool_calls_json.push_back({
          {"id", tc.id},
          {"name", tc.name},
          {"arguments", tc.arguments},
      });
    }

    set_last_error("");
    nlohmann::json res = {
        {"prompt_tokens", stats.prompt_tokens},
        {"reused_kv_tokens", stats.reused_kv_tokens},
        {"generated_tokens", stats.generated_tokens},
        {"prefill_ms", stats.prefill_ms},
        {"decode_ms", stats.decode_ms},
        {"decode_tok_s", stats.decode_tok_s},
        {"kv_cursor_pos", stats.kv_cursor_pos},
        {"kv_last_full", stats.kv_last_full},
        {"kv_format", kv_format_name(stats.kv_format)},
        {"backend", stats.backend_name},
        {"device", stats.device_name},
        {"expert_cache_hits", stats.expert_cache_hits},
        {"expert_cache_misses", stats.expert_cache_misses},
        {"expert_disk_read_bytes", stats.expert_disk_read_bytes},
        {"expert_cache_resident_bytes", stats.expert_cache_resident_bytes},
        {"stage_embed_ms", stats.stage_embed_ms},
        {"stage_dense_ms", stats.stage_dense_ms},
        {"stage_attn_ms", stats.stage_attn_ms},
        {"stage_moe_fetch_ms", stats.stage_moe_fetch_ms},
        {"stage_moe_upload_ms", stats.stage_moe_upload_ms},
        {"stage_moe_gpu_ms", stats.stage_moe_gpu_ms},
        {"stage_unembed_ms", stats.stage_unembed_ms},
        {"stage_misc_ms", stats.stage_misc_ms},
        {"decode_stage_embed_ms", stats.decode_stage_embed_ms},
        {"decode_stage_dense_ms", stats.decode_stage_dense_ms},
        {"decode_stage_attn_ms", stats.decode_stage_attn_ms},
        {"decode_stage_moe_fetch_ms", stats.decode_stage_moe_fetch_ms},
        {"decode_stage_moe_upload_ms", stats.decode_stage_moe_upload_ms},
        {"decode_stage_moe_gpu_ms", stats.decode_stage_moe_gpu_ms},
        {"decode_stage_unembed_ms", stats.decode_stage_unembed_ms},
        {"decode_stage_misc_ms", stats.decode_stage_misc_ms},
        {"decode_expert_cache_hits", stats.decode_expert_cache_hits},
        {"decode_expert_cache_misses", stats.decode_expert_cache_misses},
        {"decode_expert_disk_read_bytes", stats.decode_expert_disk_read_bytes},
        {"finish_reason", stats.finish_reason},
        {"tool_calls", tool_calls_json},
        {"checkpoint_saved", stats.checkpoint_saved},
        {"error", ""},
    };
    __android_log_print(
        ANDROID_LOG_INFO,
        "InklingNative",
        "gen_done prompt=%d reused=%d gen=%d prefill_ms=%.1f decode_ms=%.1f decode_tok_s=%.3f kv_pos=%d saved=%d "
        "tools=%zu tool_calls=%zu finish=%s "
        "dec_stages_ms=[emb=%.1f,den=%.1f,att=%.1f,fet=%.1f,upl=%.1f,gpu=%.1f,unemb=%.1f,misc=%.1f] "
        "dec_cache=[hits=%llu,misses=%llu,read_bytes=%llu,res_bytes=%zu]",
        stats.prompt_tokens,
        stats.reused_kv_tokens,
        stats.generated_tokens,
        stats.prefill_ms,
        stats.decode_ms,
        stats.decode_tok_s,
        stats.kv_cursor_pos,
        stats.checkpoint_saved ? 1 : 0,
        tools_ptr ? tools_ptr->size() : 0u,
        stats.tool_calls.size(),
        stats.finish_reason.c_str(),
        stats.decode_stage_embed_ms,
        stats.decode_stage_dense_ms,
        stats.decode_stage_attn_ms,
        stats.decode_stage_moe_fetch_ms,
        stats.decode_stage_moe_upload_ms,
        stats.decode_stage_moe_gpu_ms,
        stats.decode_stage_unembed_ms,
        stats.decode_stage_misc_ms,
        static_cast<unsigned long long>(stats.decode_expert_cache_hits),
        static_cast<unsigned long long>(stats.decode_expert_cache_misses),
        static_cast<unsigned long long>(stats.decode_expert_disk_read_bytes),
        stats.expert_cache_resident_bytes);
    return java_string(env, res.dump());
  } catch (const std::exception& e) {
    set_last_error(e.what());
    nlohmann::json err = {
        {"prompt_tokens", 0},
        {"reused_kv_tokens", 0},
        {"generated_tokens", 0},
        {"prefill_ms", 0.0},
        {"decode_ms", 0.0},
        {"decode_tok_s", 0.0},
        {"kv_cursor_pos", session->state.length},
        {"kv_last_full", session->state.kv_last_full},
        {"kv_format", kv_format_name(session->state.kv_format)},
        {"backend", session->engine ? session->engine->backend_name() : ""},
        {"device", session->engine ? session->engine->device_name() : ""},
        {"finish_reason", "error"},
        {"tool_calls", nlohmann::json::array()},
        {"checkpoint_saved", false},
        {"error", e.what()},
    };
    return java_string(env, err.dump());
  }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeGenerateChatStreaming(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring messages_json_j,
    jstring thinking_effort_j,
    jint max_new_tokens,
    jfloat temperature,
    jstring kv_ckpt_path_j,
    jobject callback) {
  return generate_chat_streaming_impl(
      env,
      handle,
      jstr_to_cpp(env, messages_json_j),
      "",
      jstr_to_cpp(env, thinking_effort_j),
      max_new_tokens,
      temperature,
      jstr_to_cpp(env, kv_ckpt_path_j),
      callback);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeGenerateChatStreamingWithTools(
    JNIEnv* env,
    jobject,
    jlong handle,
    jstring messages_json_j,
    jstring tools_json_j,
    jstring thinking_effort_j,
    jint max_new_tokens,
    jfloat temperature,
    jstring kv_ckpt_path_j,
    jobject callback) {
  return generate_chat_streaming_impl(
      env,
      handle,
      jstr_to_cpp(env, messages_json_j),
      jstr_to_cpp(env, tools_json_j),
      jstr_to_cpp(env, thinking_effort_j),
      max_new_tokens,
      temperature,
      jstr_to_cpp(env, kv_ckpt_path_j),
      callback);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeGetLastError(
    JNIEnv* env, jobject) {
  const std::string err = get_last_error();
  return java_string(env, err);
}
