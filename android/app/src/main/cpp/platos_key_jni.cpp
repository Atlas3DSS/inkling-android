#include <android/log.h>
#include <jni.h>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "platos_key_projector.h"

namespace {

constexpr const char* kTag = "PlatoKeyJNI";
thread_local std::string g_last_err;

struct PlatoKeyHandle {
  atlas::plato::NativePlatoKeyProjector proj;
  std::mutex mu;
};

std::string jstr_to_utf8(JNIEnv* env, jstring s) {
  if (!s) return {};
  const char* p = env->GetStringUTFChars(s, nullptr);
  if (!p) return {};
  std::string out(p);
  env->ReleaseStringUTFChars(s, p);
  return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeOpen(
    JNIEnv* env, jobject, jstring jPath, jstring jExpectedSha256) {
  g_last_err.clear();
  try {
    auto h = std::make_unique<PlatoKeyHandle>();
    h->proj.open(jstr_to_utf8(env, jPath), jstr_to_utf8(env, jExpectedSha256));
    __android_log_print(
        ANDROID_LOG_INFO, kTag,
        "plato_key_native_opened target=%s d_donor=%d d_target=%d sha=%.12s",
        h->proj.meta("target_id", "unknown").c_str(),
        h->proj.d_donor(), h->proj.d_target(), h->proj.key_sha256().c_str());
    return reinterpret_cast<jlong>(h.release());
  } catch (const std::exception& ex) {
    g_last_err = ex.what();
    __android_log_print(ANDROID_LOG_ERROR, kTag, "nativeOpen failed: %s", g_last_err.c_str());
    return 0;
  }
}

JNIEXPORT jbyteArray JNICALL
Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeProjectTapsToFp16(
    JNIEnv* env, jobject, jlong handle, jfloatArray jTaps, jint seqLen,
    jboolean includeBookends, jint numThreads) {
  g_last_err.clear();
  auto* h = reinterpret_cast<PlatoKeyHandle*>(handle);
  if (!h || !jTaps || seqLen < 1) {
    g_last_err = "invalid_arguments";
    return nullptr;
  }
  const jsize len = env->GetArrayLength(jTaps);
  if (len != seqLen * atlas::plato::kDonorNumTaps * atlas::plato::kDonorHidden) {
    g_last_err = "donor_taps_length_mismatch";
    return nullptr;
  }
  std::vector<float> taps(static_cast<size_t>(len));
  env->GetFloatArrayRegion(jTaps, 0, len, taps.data());
  if (env->ExceptionCheck()) return nullptr;

  try {
    std::lock_guard<std::mutex> lock(h->mu);
    auto bytes = h->proj.project_taps_to_fp16_bytes(
        taps.data(), static_cast<int>(seqLen), includeBookends == JNI_TRUE, static_cast<int>(numThreads));
    jbyteArray out = env->NewByteArray(static_cast<jsize>(bytes.size()));
    if (!out) {
      g_last_err = "oom_byte_array";
      return nullptr;
    }
    env->SetByteArrayRegion(out, 0, static_cast<jsize>(bytes.size()),
                            reinterpret_cast<const jbyte*>(bytes.data()));
    return out;
  } catch (const std::exception& ex) {
    g_last_err = ex.what();
    __android_log_print(ANDROID_LOG_ERROR, kTag, "nativeProjectTapsToFp16 failed: %s", g_last_err.c_str());
    return nullptr;
  }
}

JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeGetLastError(
    JNIEnv* env, jobject) {
  return env->NewStringUTF(g_last_err.c_str());
}

JNIEXPORT void JNICALL
Java_com_atlas3d_inkling_mobile_runtime_VoltronPlatoKeyNative_nativeClose(
    JNIEnv*, jobject, jlong handle) {
  auto* h = reinterpret_cast<PlatoKeyHandle*>(handle);
  if (!h) return;
  {
    std::lock_guard<std::mutex> lock(h->mu);
    h->proj.close();
  }
  delete h;
}

}  // extern "C"
