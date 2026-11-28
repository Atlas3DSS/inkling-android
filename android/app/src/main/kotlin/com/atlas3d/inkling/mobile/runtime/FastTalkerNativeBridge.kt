package com.atlas3d.inkling.mobile.runtime

import java.io.File

/**
 * JNI bridge for Tier 1 on-device Fast Talker (`libfast_talker_jni.so`, ARM64 KleidiAI llama.cpp).
 * Completely isolated from `libinkling_app_jni.so` so both tiers can stay RAM-resident concurrently.
 */
object FastTalkerNativeBridge {
    private val loaded: Boolean = runCatching {
        System.loadLibrary("fast_talker_jni")
        true
    }.getOrDefault(false)

    val isLoaded: Boolean get() = loaded

    fun loadModel(ggufPath: String, maxCtx: Int = 4096, nThreads: Int = 4): Long {
        if (!loaded) return 0L
        return nativeLoadModel(ggufPath, maxCtx, nThreads)
    }

    fun destroyModel(handle: Long) {
        if (!loaded || handle == 0L) return
        nativeDestroyModel(handle)
    }

    fun cancel(handle: Long) {
        if (!loaded || handle == 0L) return
        nativeCancel(handle)
    }

    fun resetKv(handle: Long) {
        if (!loaded || handle == 0L) return
        nativeResetKv(handle)
    }

    fun generateChatStreamingWithTools(
        handle: Long,
        messagesJson: String,
        toolsJson: String,
        enableThinking: Boolean,
        reasoningBudgetTokens: Int,
        maxNewTokens: Int,
        temperature: Float,
        callback: TokenStreamCallback?,
    ): String {
        if (!loaded || handle == 0L) {
            return """{"error":"fast talker session unavailable","generated_tokens":0,"finish_reason":"error","tool_calls":[]}"""
        }
        return nativeGenerateChatStreamingWithTools(
            handle,
            messagesJson,
            toolsJson,
            enableThinking,
            reasoningBudgetTokens,
            maxNewTokens,
            temperature,
            callback,
        )
    }

    fun scoreOptionLogits(
        handle: Long,
        messagesJson: String,
        optionLabelsJson: String,
    ): String {
        if (!loaded || handle == 0L) {
            return """{"ok":false,"error":"fast talker session unavailable"}"""
        }
        return nativeScoreOptionLogits(handle, messagesJson, optionLabelsJson)
    }

    fun getLastError(): String {
        if (!loaded) return "fast_talker_jni not loaded"
        return nativeGetLastError()
    }

    private external fun nativeLoadModel(ggufPath: String, maxCtx: Int, nThreads: Int): Long
    private external fun nativeDestroyModel(handle: Long)
    private external fun nativeCancel(handle: Long)
    private external fun nativeResetKv(handle: Long)
    private external fun nativeGenerateChatStreamingWithTools(
        handle: Long,
        messagesJson: String,
        toolsJson: String,
        enableThinking: Boolean,
        reasoningBudgetTokens: Int,
        maxNewTokens: Int,
        temperature: Float,
        callback: TokenStreamCallback?,
    ): String
    private external fun nativeScoreOptionLogits(
        handle: Long,
        messagesJson: String,
        optionLabelsJson: String,
    ): String
    private external fun nativeGetLastError(): String
}

interface FastTalkerRuntime {
    val isNativeLoaded: Boolean
    fun loadModel(ggufPath: String, maxCtx: Int, nThreads: Int): Long
    fun destroyModel(handle: Long)
    fun cancel(handle: Long)
    fun resetKv(handle: Long)
    fun generateChatStreamingWithTools(
        handle: Long,
        messagesJson: String,
        toolsJson: String,
        enableThinking: Boolean,
        reasoningBudgetTokens: Int,
        maxNewTokens: Int,
        temperature: Float,
        callback: TokenStreamCallback,
    ): String
    fun getLastError(): String
}

object NativeFastTalkerRuntime : FastTalkerRuntime {
    override val isNativeLoaded: Boolean get() = FastTalkerNativeBridge.isLoaded
    override fun loadModel(ggufPath: String, maxCtx: Int, nThreads: Int): Long =
        FastTalkerNativeBridge.loadModel(ggufPath, maxCtx, nThreads)
    override fun destroyModel(handle: Long) = FastTalkerNativeBridge.destroyModel(handle)
    override fun cancel(handle: Long) = FastTalkerNativeBridge.cancel(handle)
    override fun resetKv(handle: Long) = FastTalkerNativeBridge.resetKv(handle)
    override fun generateChatStreamingWithTools(
        handle: Long,
        messagesJson: String,
        toolsJson: String,
        enableThinking: Boolean,
        reasoningBudgetTokens: Int,
        maxNewTokens: Int,
        temperature: Float,
        callback: TokenStreamCallback,
    ): String = FastTalkerNativeBridge.generateChatStreamingWithTools(
        handle, messagesJson, toolsJson, enableThinking, reasoningBudgetTokens, maxNewTokens, temperature, callback,
    )
    override fun getLastError(): String = FastTalkerNativeBridge.getLastError()
}

data class FastTalkerOpenResult(
    val ok: Boolean,
    val modelFile: File? = null,
    val modelLabel: String = "",
    val error: String = "",
)

/**
 * Manages the RAM-resident Tier 1 0.8B Fast Talker session across Back/relaunch in the same process.
 */
class FastTalkerCoordinator(
    private val runtime: FastTalkerRuntime = NativeFastTalkerRuntime,
) {
    @Volatile
    private var activeHandle: Long = 0L

    @Volatile
    private var loadedFile: File? = null

    @Volatile
    private var loadedLabel: String = ""

    val isNativeLoaded: Boolean get() = runtime.isNativeLoaded
    val isReady: Boolean get() = activeHandle != 0L && loadedFile != null
    val modelLabel: String get() = loadedLabel
    val modelFile: File? get() = loadedFile

    @Synchronized
    fun open(modelFile: File, label: String, maxCtx: Int = 4096, nThreads: Int = 4): FastTalkerOpenResult {
        if (!runtime.isNativeLoaded) {
            return FastTalkerOpenResult(ok = false, error = "Fast Talker native library not loaded")
        }
        val cur = loadedFile
        if (activeHandle != 0L && cur?.absolutePath == modelFile.absolutePath) {
            return FastTalkerOpenResult(ok = true, modelFile = cur, modelLabel = loadedLabel)
        }
        close()
        val h = runtime.loadModel(modelFile.absolutePath, maxCtx, nThreads)
        if (h == 0L) {
            return FastTalkerOpenResult(
                ok = false,
                error = runtime.getLastError().ifBlank { "nativeLoadModel returned 0" },
            )
        }
        activeHandle = h
        loadedFile = modelFile
        loadedLabel = label
        return FastTalkerOpenResult(ok = true, modelFile = modelFile, modelLabel = label)
    }

    @Synchronized
    fun close() {
        val h = activeHandle
        activeHandle = 0L
        loadedFile = null
        loadedLabel = ""
        if (h != 0L) runtime.destroyModel(h)
    }

    fun cancel() {
        val h = activeHandle
        if (h != 0L) runtime.cancel(h)
    }

    fun resetKv() {
        val h = activeHandle
        if (h != 0L) runtime.resetKv(h)
    }

    @Suppress("UNCHECKED_CAST")
    fun generateChatStreamingWithTools(
        messages: List<ChatWireMessage>,
        toolsJson: String = "",
        enableThinking: Boolean = false,
        reasoningBudgetTokens: Int = -1,
        maxNewTokens: Int = 512,
        temperature: Float = 0.0f,
        shouldCancel: () -> Boolean = { false },
        onDelta: (reasoningDelta: String, contentDelta: String, liveTokPerSec: Double) -> Unit,
    ): NativeGenerateResult {
        if (shouldCancel()) return NativeGenerateResult(finishReason = "canceled")
        val h = activeHandle
        if (h == 0L) return NativeGenerateResult(finishReason = "error", error = "No active Fast Talker session")
        val raw = runtime.generateChatStreamingWithTools(
            handle = h,
            messagesJson = MiniJson.encodeChatMessagesJson(messages),
            toolsJson = toolsJson,
            enableThinking = enableThinking,
            reasoningBudgetTokens = reasoningBudgetTokens,
            maxNewTokens = maxNewTokens,
            temperature = temperature,
            callback = object : TokenStreamCallback {
                override fun isCanceled(): Boolean = shouldCancel()
                override fun onDelta(reasoningDelta: String, contentDelta: String, liveTokensPerSec: Double): Boolean {
                    if (shouldCancel()) return false
                    onDelta(reasoningDelta, contentDelta, liveTokensPerSec)
                    return !shouldCancel()
                }
            },
        )
        val obj = runCatching { MiniJson.parseObject(raw) }.getOrNull()
            ?: return NativeGenerateResult(finishReason = "error", error = "Malformed Fast Talker JSON")
        val tcs = (obj["tool_calls"] as? List<*>)
            ?.mapNotNull { entry ->
                val map = entry as? Map<String, Any?> ?: return@mapNotNull null
                val name = (map["name"] as? String)?.trim().orEmpty()
                if (name.isEmpty()) return@mapNotNull null
                NativeToolCall(
                    id = (map["id"] as? String)?.ifBlank { null } ?: "ft_${name}",
                    name = name,
                    argumentsJson = (map["arguments"] as? String).orEmpty().ifBlank { "{}" },
                )
            }
            .orEmpty()
        return NativeGenerateResult(
            promptTokens = (obj["prompt_tokens"] as? Number)?.toInt() ?: 0,
            reusedKvTokens = (obj["reused_kv_tokens"] as? Number)?.toInt() ?: 0,
            generatedTokens = (obj["generated_tokens"] as? Number)?.toInt() ?: 0,
            prefillMs = (obj["prefill_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeMs = (obj["decode_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeTokPerSec = (obj["decode_tok_s"] as? Number)?.toDouble() ?: 0.0,
            kvCursorPos = (obj["kv_cursor_pos"] as? Number)?.toInt() ?: 0,
            backend = (obj["backend"] as? String) ?: "llama-kleidiai",
            device = (obj["device"] as? String) ?: "ARM64 KleidiAI",
            finishReason = (obj["finish_reason"] as? String).orEmpty(),
            toolCalls = tcs,
            checkpointSaved = false,
            error = (obj["error"] as? String).orEmpty(),
        )
    }
}

object FastTalkerSessionStore {
    @Volatile
    private var shared: FastTalkerCoordinator = FastTalkerCoordinator()

    @Synchronized
    fun getOrCreate(): FastTalkerCoordinator = shared

    @Synchronized
    fun installForTest(coordinator: FastTalkerCoordinator) {
        shared = coordinator
    }
}
