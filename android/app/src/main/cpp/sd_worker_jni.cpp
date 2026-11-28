#include <jni.h>
#include <android/log.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "stable-diffusion.h"

namespace {

constexpr const char* kTag = "SdWorkerJNI";

struct SdHandle {
  sd_ctx_t* ctx = nullptr;
  std::mutex mu;
  std::string model_path;
};

thread_local std::string g_last_err;

void sd_android_log_cb(enum sd_log_level_t level, const char* text, void*) {
  if (!text) return;
  int prio = ANDROID_LOG_INFO;
  if (level == SD_LOG_WARN) prio = ANDROID_LOG_WARN;
  else if (level == SD_LOG_ERROR) prio = ANDROID_LOG_ERROR;
  else if (level == SD_LOG_DEBUG || level == SD_LOG_VERBOSE) return;
  __android_log_print(prio, kTag, "%s", text);
}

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
Java_com_atlas3d_inkling_mobile_runtime_SdNeuralImageWorker_nativeInit(
    JNIEnv* env, jobject, jstring jModelPath, jint nThreads) {
  g_last_err.clear();
  sd_set_log_callback(sd_android_log_cb, nullptr);
  const std::string model_path = jstr_to_utf8(env, jModelPath);
  if (model_path.empty()) {
    g_last_err = "empty_model_path";
    return 0;
  }

  sd_ctx_opt_t* opt = sd_ctx_opt_create();
  if (!opt) {
    g_last_err = "sd_ctx_opt_create_failed";
    return 0;
  }
  sd_status_t st = sd_opt_set_string(opt, "model_path", model_path.c_str());
  if (st == SD_STATUS_OK) st = sd_opt_set_int(opt, "n_threads", nThreads > 0 ? nThreads : 6);

  sd_ctx_t* ctx = nullptr;
  if (st == SD_STATUS_OK) {
    st = sd_ctx_create(opt, &ctx);
  }
  sd_opt_free(opt);

  if (st != SD_STATUS_OK || !ctx) {
    const char* err = sd_get_last_error();
    g_last_err = err ? err : ("sd_ctx_create_status_" + std::to_string(static_cast<int>(st)));
    __android_log_print(ANDROID_LOG_ERROR, kTag, "nativeInit failed: %s", g_last_err.c_str());
    return 0;
  }

  auto* h = new SdHandle();
  h->ctx = ctx;
  h->model_path = model_path;
  __android_log_print(ANDROID_LOG_INFO, kTag, "sd_worker_loaded model=%s threads=%d",
                      model_path.c_str(), static_cast<int>(nThreads));
  return reinterpret_cast<jlong>(h);
}

JNIEXPORT jbyteArray JNICALL
Java_com_atlas3d_inkling_mobile_runtime_SdNeuralImageWorker_nativeGenerateRgb(
    JNIEnv* env, jobject, jlong handle, jstring jPrompt, jint width, jint height,
    jint steps, jfloat cfgScale, jlong seed) {
  g_last_err.clear();
  auto* h = reinterpret_cast<SdHandle*>(handle);
  if (!h || !h->ctx) {
    g_last_err = "invalid_sd_handle";
    return nullptr;
  }
  const std::string prompt = jstr_to_utf8(env, jPrompt);
  std::lock_guard<std::mutex> lock(h->mu);

  sd_img_gen_opt_t* opt = sd_img_gen_opt_create();
  if (!opt) {
    g_last_err = "sd_img_gen_opt_create_failed";
    return nullptr;
  }

  sd_status_t st = sd_opt_set_string(opt, "prompt", prompt.c_str());
  if (st == SD_STATUS_OK) st = sd_opt_set_int(opt, "width", width);
  if (st == SD_STATUS_OK) st = sd_opt_set_int(opt, "height", height);
  if (st == SD_STATUS_OK) st = sd_opt_set_int(opt, "seed", seed);
  if (st == SD_STATUS_OK) st = sd_opt_set_int(opt, "sample.steps", steps);
  if (st == SD_STATUS_OK) st = sd_opt_set_float(opt, "sample.guidance.txt_cfg", static_cast<double>(cfgScale));
  if (st == SD_STATUS_OK) st = sd_opt_set_string(opt, "sample.method", "euler");

  sd_result_t* res = nullptr;
  if (st == SD_STATUS_OK) {
    st = sd_generate_image(h->ctx, opt, &res);
  }
  sd_opt_free(opt);

  if (st != SD_STATUS_OK || !res || sd_result_get_image_count(res) == 0) {
    const char* err = sd_get_last_error();
    g_last_err = err ? err : ("sd_generate_image_status_" + std::to_string(static_cast<int>(st)));
    __android_log_print(ANDROID_LOG_ERROR, kTag, "nativeGenerateRgb failed: %s", g_last_err.c_str());
    if (res) sd_result_free(res);
    return nullptr;
  }

  const sd_tensor_t* img = sd_result_get_image(res, 0);
  const size_t nbytes = img ? sd_tensor_byte_size(img) : 0;
  const void* ptr = img ? sd_tensor_data(img) : nullptr;
  jbyteArray out = nullptr;
  if (ptr && nbytes > 0) {
    out = env->NewByteArray(static_cast<jsize>(nbytes));
    if (out) {
      env->SetByteArrayRegion(out, 0, static_cast<jsize>(nbytes), static_cast<const jbyte*>(ptr));
    }
  } else {
    g_last_err = "empty_image_tensor";
  }
  sd_result_free(res);
  return out;
}

JNIEXPORT jstring JNICALL
Java_com_atlas3d_inkling_mobile_runtime_SdNeuralImageWorker_nativeGetLastError(JNIEnv* env, jobject) {
  return env->NewStringUTF(g_last_err.c_str());
}

JNIEXPORT void JNICALL
Java_com_atlas3d_inkling_mobile_runtime_SdNeuralImageWorker_nativeDestroy(JNIEnv*, jobject, jlong handle) {
  auto* h = reinterpret_cast<SdHandle*>(handle);
  if (!h) return;
  {
    std::lock_guard<std::mutex> lock(h->mu);
    if (h->ctx) {
      sd_ctx_free(h->ctx);
      h->ctx = nullptr;
    }
  }
  delete h;
}

}  // extern "C"
