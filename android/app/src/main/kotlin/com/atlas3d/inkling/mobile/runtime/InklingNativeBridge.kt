package com.atlas3d.inkling.mobile.runtime

/**
 * Safe JNI gateway to libinkling_app_jni.so (Track 1 / Step 2A+2B native core).
 * Uses runCatching on System.loadLibrary so JVM unit tests run without native host binaries.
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

    fun saveKvCheckpoint(
        path: String,
        sessionId: String,
        promptSeed: String,
        cursorPos: Int,
        payloadBytes: ByteArray,
    ): Boolean {
        if (!loaded) return false
        return nativeSaveKvCheckpoint(path, sessionId, promptSeed, cursorPos, payloadBytes)
    }

    fun loadKvCheckpointPos(
        path: String,
        sessionId: String,
        promptSeed: String,
    ): Int {
        if (!loaded) return -1
        return nativeLoadKvCheckpointPos(path, sessionId, promptSeed)
    }

    private external fun nativeProbeDeviceJson(workDir: String, ufsMb: Int): String
    private external fun nativeSha256FileHex(path: String): String
    private external fun nativeSaveKvCheckpoint(
        path: String,
        sessionId: String,
        promptSeed: String,
        cursorPos: Int,
        payloadBytes: ByteArray,
    ): Boolean
    private external fun nativeLoadKvCheckpointPos(
        path: String,
        sessionId: String,
        promptSeed: String,
    ): Int
}
