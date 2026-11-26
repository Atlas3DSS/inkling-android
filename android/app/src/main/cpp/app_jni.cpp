#include "inkling/kv_checkpoint.h"
#include "inkling/probe.h"
#include "inkling/sha256.h"

#include <cstdint>
#include <fcntl.h>
#include <jni.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

std::string jstr_to_cpp(JNIEnv* env, jstring s) {
  if (!s) return "";
  const char* p = env->GetStringUTFChars(s, nullptr);
  std::string out = p ? p : "";
  if (p) env->ReleaseStringUTFChars(s, p);
  return out;
}

void build_app_kv_identities(const std::string& session_id,
                             const std::string& prompt_seed,
                             inkling::KvCheckpointProducerIdentity* prod,
                             inkling::KvCheckpointReaderIdentity* reader,
                             inkling::KvNumericalSettings* num,
                             inkling::Sha256Digest* prompt_sha,
                             inkling::Sha256Digest* ns_sha) {
  static constexpr char kPackTag[] = "atlas-inkling-mobile-app-v1";
  const auto pack_sha = inkling::sha256_bytes(kPackTag, sizeof(kPackTag) - 1);
  const std::string eff_session = session_id.empty() ? "default-session" : session_id;
  const std::string eff_prompt = prompt_seed.empty() ? eff_session : prompt_seed;

  *prompt_sha = inkling::sha256_bytes(eff_prompt.data(), eff_prompt.size());
  *ns_sha = inkling::hash_namespace_template_v1(eff_session, "atlas-inkling-chat-v1");

  if (prod) {
    *prod = {};
    prod->pack_sha256 = pack_sha;
    prod->backend_id = INKLING_BACKEND_TRACK1_GGUF_VULKAN;
    prod->backend_layout_version = 1;
    prod->act_dtype = INKLING_ACT_F16;
    prod->swa_type_k = INKLING_KV_F16;
    prod->swa_type_v = INKLING_KV_F16;
    prod->full_type_k = INKLING_KV_F16;
    prod->full_type_v = INKLING_KV_F16;
    prod->max_ctx_at_save = 8192;
  }

  if (reader) {
    *reader = {};
    reader->identity_known = true;
    reader->pack_sha256 = pack_sha;
    reader->backend_id = INKLING_BACKEND_TRACK1_GGUF_VULKAN;
    reader->backend_layout_version = 1;
    reader->act_dtype = INKLING_ACT_F16;
    reader->swa_type_k = INKLING_KV_F16;
    reader->swa_type_v = INKLING_KV_F16;
    reader->full_type_k = INKLING_KV_F16;
    reader->full_type_v = INKLING_KV_F16;
    reader->max_ctx_capacity = 8192;
  }

  if (num) {
    *num = {};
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
  return env->NewStringUTF(json.c_str());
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

extern "C" JNIEXPORT jboolean JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeSaveKvCheckpoint(
    JNIEnv* env, jobject, jstring path, jstring session_id, jstring prompt_seed,
    jint cursor_pos, jbyteArray payload_bytes) {
  const std::string out_path = jstr_to_cpp(env, path);
  if (out_path.empty()) return JNI_FALSE;

  inkling::KvCheckpointProducerIdentity prod;
  inkling::KvNumericalSettings num;
  inkling::Sha256Digest prompt_sha{};
  inkling::Sha256Digest ns_sha{};
  build_app_kv_identities(jstr_to_cpp(env, session_id), jstr_to_cpp(env, prompt_seed),
                          &prod, nullptr, &num, &prompt_sha, &ns_sha);

  inkling::KvStateSnapshot snap{};
  snap.has_media = false;
  snap.pos = cursor_pos >= 0 ? static_cast<std::uint32_t>(cursor_pos) : 0u;
  snap.prompt_sha256 = prompt_sha;
  snap.namespace_sha256 = ns_sha;
  snap.swa_positions = {0};
  snap.full_positions = {0};
  snap.full_kv_bytes = {1};
  snap.loop_conv_state_bytes = {1};
  snap.boundary_logits = {0.0f};

  if (payload_bytes != nullptr) {
    const jsize n = env->GetArrayLength(payload_bytes);
    if (n > 0) {
      snap.swa_kv_bytes.resize(static_cast<std::size_t>(n));
      env->GetByteArrayRegion(payload_bytes, 0, n,
                              reinterpret_cast<jbyte*>(snap.swa_kv_bytes.data()));
    }
  }
  if (snap.swa_kv_bytes.empty()) {
    snap.swa_kv_bytes = {0};
  }

  std::string err;
  const auto st = inkling::KvCheckpointStore::save_v1(out_path, prod, num, snap, &err);
  return st == INKLING_OK ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_atlas3d_inkling_mobile_runtime_InklingNativeBridge_nativeLoadKvCheckpointPos(
    JNIEnv* env, jobject, jstring path, jstring session_id, jstring prompt_seed) {
  const std::string in_path = jstr_to_cpp(env, path);
  if (in_path.empty()) return -1;

  inkling::KvCheckpointReaderIdentity reader;
  inkling::KvNumericalSettings num;
  inkling::Sha256Digest prompt_sha{};
  inkling::Sha256Digest ns_sha{};
  build_app_kv_identities(jstr_to_cpp(env, session_id), jstr_to_cpp(env, prompt_seed),
                          nullptr, &reader, &num, &prompt_sha, &ns_sha);

  inkling::KvStateSnapshot loaded{};
  std::string err;
  const auto st = inkling::KvCheckpointStore::load_v1(
      in_path, reader, num, prompt_sha, ns_sha, 1, &loaded, &err);
  if (st != INKLING_OK) return -1;
  return static_cast<jint>(loaded.pos);
}
