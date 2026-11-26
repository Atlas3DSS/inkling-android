package com.atlas3d.inkling.mobile.runtime

/**
 * Safe JNI gateway to libinkling_app_jni.so (device probe + native SHA-256 verification).
 * Inference execution and genuine KV checkpointing will bind here when runtime inference is wired.
 */
object InklingNativeBridge {
    private val loaded: Boolean = runCatching {
        System.loadLibrary("inkling_app_jni")
        true
    }.getOrDefault(false)

    val isLoaded: Boolean get() = loaded

    fun probeDeviceJson(workDir: String, ufsMb: Int = 4): String {
        if (!loaded) {
            return """{"backend":"jvm-preview","note":"native library not loaded on JVM host"}"""
        }
        return nativeProbeDeviceJson(workDir, ufsMb)
    }

    fun sha256FileHex(path: String): String? {
        if (!loaded) return null
        return nativeSha256FileHex(path).takeIf { it.length == 64 }
    }

    private external fun nativeProbeDeviceJson(workDir: String, ufsMb: Int): String
    private external fun nativeSha256FileHex(path: String): String
}
