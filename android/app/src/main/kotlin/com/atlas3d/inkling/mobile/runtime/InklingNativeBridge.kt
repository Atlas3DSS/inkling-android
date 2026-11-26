package com.atlas3d.inkling.mobile.runtime

/**
 * Callback invoked from native C++ on each decoded delta during `nativeGenerateChatStreaming`.
 * Return `false` to cancel generation early.
 */
fun interface TokenStreamCallback {
    fun onDelta(reasoningDelta: String, contentDelta: String, liveTokensPerSec: Double): Boolean
    fun isCanceled(): Boolean = false
}

/**
 * Determinate load/verification progress callback invoked synchronously on the calling JNI thread.
 */
fun interface ModelLoadProgressCallback {
    fun onProgress(stage: String, doneBytes: Long, totalBytes: Long)
}

/**
 * Safe JNI gateway to `libinkling_app_jni.so` (device probe, native SHA-256 verification,
 * checkpoint inspection, and live Vulkan + KleidiAI `ingine_portable` streaming sessions).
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

    fun inspectModelDirJson(modelDir: String): String {
        if (!loaded) {
            return """{"valid":false,"error":"native library not loaded on JVM host","total_weight_bytes":0,"exl3_layers":0}"""
        }
        return nativeInspectModelDirJson(modelDir)
    }

    fun createSession(
        modelDir: String,
        maxCtx: Int = 2048,
        expertCacheMb: Int = 512,
        kvLastFull: Boolean = true,
        kvFormat: Int = 1,
    ): Long {
        if (!loaded) return 0L
        return nativeCreateSession(modelDir, maxCtx, expertCacheMb, kvLastFull, kvFormat)
    }

    fun createSessionWithOptions(
        modelDir: String,
        maxCtx: Int = 2048,
        expertCacheMb: Int = 512,
        kvLastFull: Boolean = true,
        kvFormat: Int = 1,
        verifiedPackageSha256Hex: String = "",
        progressCallback: ModelLoadProgressCallback? = null,
    ): Long {
        if (!loaded) return 0L
        return nativeCreateSessionWithOptions(
            modelDir,
            maxCtx,
            expertCacheMb,
            kvLastFull,
            kvFormat,
            verifiedPackageSha256Hex,
            progressCallback,
        )
    }

    fun getSessionPackageSha256(handle: Long): String {
        if (!loaded || handle == 0L) return ""
        return nativeGetSessionPackageSha256(handle)
    }

    fun measureFsVerityJson(path: String): String {
        if (!loaded) return """{"supported":false,"verified":false,"immutable":false,"error":"native library not loaded"}"""
        return nativeMeasureFsVerityJson(path)
    }

    fun enableAndMeasureFsVerityJson(path: String): String {
        if (!loaded) return """{"supported":false,"verified":false,"immutable":false,"error":"native library not loaded"}"""
        return nativeEnableAndMeasureFsVerityJson(path)
    }

    fun destroySession(handle: Long) {
        if (!loaded || handle == 0L) return
        nativeDestroySession(handle)
    }

    fun cancelGeneration(handle: Long) {
        if (!loaded || handle == 0L) return
        nativeCancelGeneration(handle)
    }

    fun resetConversation(handle: Long) {
        if (!loaded || handle == 0L) return
        nativeResetConversation(handle)
    }

    fun generateChatStreaming(
        handle: Long,
        messagesJson: String,
        thinkingEffort: String,
        maxNewTokens: Int,
        temperature: Float,
        kvCkptPath: String,
        callback: TokenStreamCallback?,
    ): String {
        if (!loaded || handle == 0L) {
            return """{"error":"native inference session unavailable","generated_tokens":0,"checkpoint_saved":false}"""
        }
        return nativeGenerateChatStreaming(
            handle,
            messagesJson,
            thinkingEffort,
            maxNewTokens,
            temperature,
            kvCkptPath,
            callback,
        )
    }

    fun generateChatStreamingWithTools(
        handle: Long,
        messagesJson: String,
        toolsJson: String,
        thinkingEffort: String,
        maxNewTokens: Int,
        temperature: Float,
        kvCkptPath: String,
        callback: TokenStreamCallback?,
    ): String {
        if (!loaded || handle == 0L) {
            return """{"error":"native inference session unavailable","generated_tokens":0,"checkpoint_saved":false}"""
        }
        return nativeGenerateChatStreamingWithTools(
            handle,
            messagesJson,
            toolsJson,
            thinkingEffort,
            maxNewTokens,
            temperature,
            kvCkptPath,
            callback,
        )
    }

    fun getLastError(): String {
        if (!loaded) return "native library not loaded"
        return nativeGetLastError()
    }

    private external fun nativeProbeDeviceJson(workDir: String, ufsMb: Int): String
    private external fun nativeSha256FileHex(path: String): String
    private external fun nativeInspectModelDirJson(modelDir: String): String
    private external fun nativeCreateSession(
        modelDir: String,
        maxCtx: Int,
        expertCacheMb: Int,
        kvLastFull: Boolean,
        kvFormat: Int,
    ): Long
    private external fun nativeCreateSessionWithOptions(
        modelDir: String,
        maxCtx: Int,
        expertCacheMb: Int,
        kvLastFull: Boolean,
        kvFormat: Int,
        verifiedPackageSha256Hex: String,
        progressCallback: ModelLoadProgressCallback?,
    ): Long
    private external fun nativeGetSessionPackageSha256(handle: Long): String
    private external fun nativeMeasureFsVerityJson(path: String): String
    private external fun nativeEnableAndMeasureFsVerityJson(path: String): String
    private external fun nativeDestroySession(handle: Long)
    private external fun nativeCancelGeneration(handle: Long)
    private external fun nativeResetConversation(handle: Long)
    private external fun nativeGenerateChatStreaming(
        handle: Long,
        messagesJson: String,
        thinkingEffort: String,
        maxNewTokens: Int,
        temperature: Float,
        kvCkptPath: String,
        callback: TokenStreamCallback?,
    ): String
    private external fun nativeGenerateChatStreamingWithTools(
        handle: Long,
        messagesJson: String,
        toolsJson: String,
        thinkingEffort: String,
        maxNewTokens: Int,
        temperature: Float,
        kvCkptPath: String,
        callback: TokenStreamCallback?,
    ): String
    private external fun nativeGetLastError(): String
}
