package com.atlas3d.inkling.mobile.runtime

import com.atlas3d.inkling.mobile.data.ThinkingMode
import java.io.File

data class NativeSessionOpenResult(
    val ok: Boolean,
    val handle: Long = 0L,
    val modelDir: File? = null,
    val error: String = "",
)

data class NativeGenerateResult(
    val promptTokens: Int = 0,
    val reusedKvTokens: Int = 0,
    val generatedTokens: Int = 0,
    val prefillMs: Double = 0.0,
    val decodeMs: Double = 0.0,
    val decodeTokPerSec: Double = 0.0,
    val kvCursorPos: Int = 0,
    val kvLastFull: Boolean = true,
    val kvFormat: String = "fp8",
    val backend: String = "",
    val device: String = "",
    val finishReason: String = "",
    val checkpointSaved: Boolean = false,
    val error: String = "",
)

interface InferenceRuntime {
    val isNativeLoaded: Boolean
    fun createSession(modelDir: String, maxCtx: Int, expertCacheMb: Int, kvLastFull: Boolean, kvFormat: Int): Long
    fun destroySession(handle: Long)
    fun cancelGeneration(handle: Long)
    fun resetConversation(handle: Long)
    fun generateChatStreaming(
        handle: Long,
        messagesJson: String,
        thinkingEffort: String,
        maxNewTokens: Int,
        temperature: Float,
        kvCkptPath: String,
        callback: TokenStreamCallback,
    ): String
    fun getLastError(): String
}

object NativeInferenceRuntime : InferenceRuntime {
    override val isNativeLoaded: Boolean get() = InklingNativeBridge.isLoaded

    override fun createSession(
        modelDir: String,
        maxCtx: Int,
        expertCacheMb: Int,
        kvLastFull: Boolean,
        kvFormat: Int,
    ): Long = InklingNativeBridge.createSession(modelDir, maxCtx, expertCacheMb, kvLastFull, kvFormat)

    override fun destroySession(handle: Long) = InklingNativeBridge.destroySession(handle)

    override fun cancelGeneration(handle: Long) = InklingNativeBridge.cancelGeneration(handle)

    override fun resetConversation(handle: Long) = InklingNativeBridge.resetConversation(handle)

    override fun generateChatStreaming(
        handle: Long,
        messagesJson: String,
        thinkingEffort: String,
        maxNewTokens: Int,
        temperature: Float,
        kvCkptPath: String,
        callback: TokenStreamCallback,
    ): String = InklingNativeBridge.generateChatStreaming(
        handle,
        messagesJson,
        thinkingEffort,
        maxNewTokens,
        temperature,
        kvCkptPath,
        callback,
    )

    override fun getLastError(): String = InklingNativeBridge.getLastError()
}

/**
 * Manages the active `PortableEngine` native session lifecycle, token-by-token streaming,
 * cancellation, and `INGCKPT1` KV checkpoint persistence.
 */
class ChatRuntimeCoordinator(
    private val runtime: InferenceRuntime = NativeInferenceRuntime,
) {
    @Volatile
    private var activeHandle: Long = 0L

    @Volatile
    private var loadedModelDir: File? = null

    @Volatile
    private var shuttingDown = false

    val isNativeLoaded: Boolean get() = runtime.isNativeLoaded
    val isSessionReady: Boolean get() = activeHandle != 0L && loadedModelDir != null
    val currentModelDir: File? get() = loadedModelDir

    @Synchronized
    fun openSession(
        modelDir: File,
        maxCtx: Int = 2048,
        expertCacheMb: Int = 512,
        kvLastFull: Boolean = true,
        kvFormat: Int = 1,
    ): NativeSessionOpenResult {
        if (shuttingDown) return NativeSessionOpenResult(ok = false, error = "Session coordinator closed")
        if (!runtime.isNativeLoaded) {
            return NativeSessionOpenResult(ok = false, error = "Native library not loaded")
        }
        val current = loadedModelDir
        if (activeHandle != 0L && current?.absolutePath == modelDir.absolutePath) {
            return NativeSessionOpenResult(ok = true, handle = activeHandle, modelDir = current)
        }
        closeSession()
        val handle = runtime.createSession(modelDir.absolutePath, maxCtx, expertCacheMb, kvLastFull, kvFormat)
        if (handle == 0L) {
            val err = runtime.getLastError().ifBlank { "nativeCreateSession returned 0" }
            return NativeSessionOpenResult(ok = false, error = err)
        }
        if (shuttingDown) {
            runtime.destroySession(handle)
            return NativeSessionOpenResult(ok = false, error = "Session coordinator closed")
        }
        activeHandle = handle
        loadedModelDir = modelDir
        return NativeSessionOpenResult(ok = true, handle = handle, modelDir = modelDir)
    }

    @Synchronized
    fun closeSession() {
        val h = activeHandle
        activeHandle = 0L
        loadedModelDir = null
        if (h != 0L) {
            runtime.destroySession(h)
        }
    }

    fun resetConversation() {
        val h = activeHandle
        if (h != 0L) {
            runtime.resetConversation(h)
        }
    }

    fun cancelGeneration() {
        val h = activeHandle
        if (h != 0L) {
            runtime.cancelGeneration(h)
        }
    }

    fun requestShutdown() {
        shuttingDown = true
        cancelGeneration()
    }

    fun generateChatStreaming(
        messages: List<Pair<String, String>>,
        thinkingMode: ThinkingMode,
        maxNewTokens: Int = 512,
        temperature: Float = 0.0f,
        kvCkptFile: File? = null,
        shouldCancel: () -> Boolean = { false },
        onDelta: (reasoningDelta: String, contentDelta: String, liveTokPerSec: Double) -> Unit,
    ): NativeGenerateResult {
        if (shouldCancel() || shuttingDown) return NativeGenerateResult(finishReason = "canceled")
        val h = activeHandle
        if (h == 0L) {
            return NativeGenerateResult(finishReason = "error", error = "No active native model session")
        }
        val effort = when (thinkingMode) {
            ThinkingMode.OFF -> "none"
            ThinkingMode.LOW -> "low"
            ThinkingMode.MEDIUM -> "medium"
        }
        val messagesJson = MiniJson.encodeMessagesJson(messages)
        val deliver = onDelta
        val raw = runtime.generateChatStreaming(
            handle = h,
            messagesJson = messagesJson,
            thinkingEffort = effort,
            maxNewTokens = maxNewTokens,
            temperature = temperature,
            kvCkptPath = kvCkptFile?.absolutePath.orEmpty(),
            callback = object : TokenStreamCallback {
                override fun isCanceled(): Boolean = shuttingDown || shouldCancel()

                override fun onDelta(reasoningDelta: String, contentDelta: String, liveTokensPerSec: Double): Boolean {
                    if (isCanceled()) return false
                    deliver(reasoningDelta, contentDelta, liveTokensPerSec)
                    return !isCanceled()
                }
            },
        )
        return parseGenerateResult(raw)
    }

    private fun parseGenerateResult(raw: String): NativeGenerateResult {
        val obj = runCatching { MiniJson.parseObject(raw) }.getOrNull()
            ?: return NativeGenerateResult(finishReason = "error", error = "Malformed native stats JSON")
        return NativeGenerateResult(
            promptTokens = (obj["prompt_tokens"] as? Number)?.toInt() ?: 0,
            reusedKvTokens = (obj["reused_kv_tokens"] as? Number)?.toInt() ?: 0,
            generatedTokens = (obj["generated_tokens"] as? Number)?.toInt() ?: 0,
            prefillMs = (obj["prefill_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeMs = (obj["decode_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeTokPerSec = (obj["decode_tok_s"] as? Number)?.toDouble() ?: 0.0,
            kvCursorPos = (obj["kv_cursor_pos"] as? Number)?.toInt() ?: 0,
            kvLastFull = obj["kv_last_full"] as? Boolean ?: true,
            kvFormat = (obj["kv_format"] as? String) ?: "fp8",
            backend = (obj["backend"] as? String).orEmpty(),
            device = (obj["device"] as? String).orEmpty(),
            finishReason = (obj["finish_reason"] as? String).orEmpty(),
            checkpointSaved = obj["checkpoint_saved"] as? Boolean ?: false,
            error = (obj["error"] as? String).orEmpty(),
        )
    }
}
