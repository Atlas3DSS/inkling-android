#include "inkling/probe.h"
#include "inkling/sha256.h"

#include <cstdint>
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
