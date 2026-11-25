#include "inkling/kv_checkpoint.h"
#include "inkling/probe.h"
#include "inkling/self_tests.h"
#include "inkling/sha256.h"

#include <fcntl.h>
#include <jni.h>
#include <string>
#include <unistd.h>

namespace {

std::string jstr_to_cpp(JNIEnv* env, jstring s) {
  if (!s) return "";
  const char* p = env->GetStringUTFChars(s, nullptr);
  std::string out = p ? p : "";
  if (p) env->ReleaseStringUTFChars(s, p);
  return out;
}

void build_death_fixture(std::uint64_t seed, inkling::KvCheckpointProducerIdentity* prod,
                         inkling::KvCheckpointReaderIdentity* reader,
                         inkling::KvNumericalSettings* num, inkling::KvStateSnapshot* snap) {
  const std::string tag = "g0b-death-" + std::to_string(seed);
  const auto pack_sha = inkling::sha256_bytes(tag.data(), tag.size());
  const auto prompt_sha = inkling::sha256_bytes("death-prompt", 12);
  const auto ns_sha = inkling::sha256_bytes("death-ns", 8);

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

  *num = {};

  *snap = {};
  snap->has_media = false;
  snap->pos = static_cast<std::uint32_t>(100 + (seed % 1000));
  snap->prompt_sha256 = prompt_sha;
  snap->namespace_sha256 = ns_sha;
  snap->swa_positions = {10, 11, 12};
  snap->swa_kv_bytes = {1, 3, 5, 7};
  snap->full_positions = {0, 99};
  snap->full_kv_bytes = {2, 4, 6, 8};
  snap->loop_conv_state_bytes = {9, 8, 7, 6};
  snap->boundary_logits = {0.5f, -1.25f, 3.75f};
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_probe_NativeProbe_nativeRunProbeJson(JNIEnv* env, jobject,
                                                              jstring work_dir, jint ufs_mb) {
  inkling::ProbeOptions opts;
  opts.work_dir = jstr_to_cpp(env, work_dir);
  opts.ufs_mb = ufs_mb > 0 ? static_cast<std::uint32_t>(ufs_mb) : 4u;
  opts.probe_vulkan = true;
  const std::string json = inkling::run_device_probe_json(opts);
  return env->NewStringUTF(json.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_probe_NativeProbe_nativeRunContractSelfTestsJson(JNIEnv* env, jobject,
                                                                          jstring work_dir) {
  int failed = 0;
  const std::string json =
      inkling::tests::run_all_contract_suites_json(jstr_to_cpp(env, work_dir), &failed);
  return env->NewStringUTF(json.c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_atlas3d_inkling_probe_NativeProbe_nativeWriteDeathTestCheckpoint(JNIEnv* env, jobject,
                                                                          jstring ckpt_path,
                                                                          jlong seed) {
  const std::string path = jstr_to_cpp(env, ckpt_path);
  inkling::KvCheckpointProducerIdentity prod;
  inkling::KvCheckpointReaderIdentity reader;
  inkling::KvNumericalSettings num;
  inkling::KvStateSnapshot snap;
  build_death_fixture(static_cast<std::uint64_t>(seed), &prod, &reader, &num, &snap);

  std::string err;
  if (inkling::KvCheckpointStore::save_v1(path, prod, num, snap, &err) != INKLING_OK) {
    return JNI_FALSE;
  }
  // Simulate an interrupted later writer leaving an orphan incomplete temp file before SIGKILL.
  const std::string orphan = path + ".tmp.orphan_uncommitted";
  const int ofd = ::open(orphan.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
  if (ofd >= 0) {
    const char partial[] = "INKV_PARTIAL";
    if (::write(ofd, partial, sizeof(partial)) < 0) {
      ::close(ofd);
      return JNI_FALSE;
    }
    ::close(ofd);
  }
  return JNI_TRUE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_atlas3d_inkling_probe_NativeProbe_nativeVerifyDeathTestCheckpoint(JNIEnv* env, jobject,
                                                                           jstring ckpt_path,
                                                                           jlong seed) {
  const std::string path = jstr_to_cpp(env, ckpt_path);
  inkling::KvCheckpointProducerIdentity prod;
  inkling::KvCheckpointReaderIdentity reader;
  inkling::KvNumericalSettings num;
  inkling::KvStateSnapshot expected;
  build_death_fixture(static_cast<std::uint64_t>(seed), &prod, &reader, &num, &expected);

  inkling::KvStateSnapshot loaded;
  std::string err;
  const auto st = inkling::KvCheckpointStore::load_v1(
      path, reader, num, expected.prompt_sha256, expected.namespace_sha256, 1, &loaded, &err);
  if (st != INKLING_OK || !(loaded == expected)) {
    return JNI_FALSE;
  }
  const std::string orphan = path + ".tmp.orphan_uncommitted";
  ::unlink(orphan.c_str());
  return JNI_TRUE;
}
