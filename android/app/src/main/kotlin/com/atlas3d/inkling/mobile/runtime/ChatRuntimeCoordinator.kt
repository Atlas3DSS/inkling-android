package com.atlas3d.inkling.mobile.runtime

import com.atlas3d.inkling.mobile.data.ModelAvailability
import com.atlas3d.inkling.mobile.data.ThinkingMode
import java.io.File

data class NativeSessionOpenResult(
    val ok: Boolean,
    val handle: Long = 0L,
    val modelDir: File? = null,
    val packageSha256Hex: String = "",
    val error: String = "",
)

data class NativeToolCall(
    val id: String,
    val name: String,
    val argumentsJson: String,
)

data class ChatWireMessage(
    val role: String,
    val content: String? = null,
    val name: String? = null,
    val toolCallId: String? = null,
    val toolCalls: List<NativeToolCall> = emptyList(),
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
    val expertCacheHits: Long = 0L,
    val expertCacheMisses: Long = 0L,
    val expertDiskReadBytes: Long = 0L,
    val stageEmbedMs: Double = 0.0,
    val stageDenseMs: Double = 0.0,
    val stageAttnMs: Double = 0.0,
    val stageMoeFetchMs: Double = 0.0,
    val stageMoeUploadMs: Double = 0.0,
    val stageMoeGpuMs: Double = 0.0,
    val stageUnembedMs: Double = 0.0,
    val stageMiscMs: Double = 0.0,
    val decodeStageEmbedMs: Double = 0.0,
    val decodeStageDenseMs: Double = 0.0,
    val decodeStageAttnMs: Double = 0.0,
    val decodeStageMoeFetchMs: Double = 0.0,
    val decodeStageMoeUploadMs: Double = 0.0,
    val decodeStageMoeGpuMs: Double = 0.0,
    val decodeStageUnembedMs: Double = 0.0,
    val decodeStageMiscMs: Double = 0.0,
    val decodeExpertCacheHits: Long = 0L,
    val decodeExpertCacheMisses: Long = 0L,
    val decodeExpertDiskReadBytes: Long = 0L,
    val finishReason: String = "",
    val toolCalls: List<NativeToolCall> = emptyList(),
    val checkpointSaved: Boolean = false,
    val error: String = "",
)

/**
 * Computes safe bounded EXL3 expert LRU cache sizing across physical Android RAM tiers,
 * accounting for modem/firmware carveout in `ActivityManager.MemoryInfo.totalMem`.
 */
object DeviceMemoryBudget {
    private const val MIB = 1024L * 1024L

    fun recommendedExpertCacheMb(totalRamBytes: Long): Int = when {
        totalRamBytes <= 0L -> 512
        totalRamBytes < 6_500L * MIB -> 384
        totalRamBytes < 10_000L * MIB -> 1024
        totalRamBytes < 14_000L * MIB -> 3072
        else -> 4096
    }
}

/**
 * Process-scoped holder retaining the active `PortableEngine` session across `Activity`
 * `Back` + warm relaunch so returning to the app reuses loaded weights in 0 ms.
 */
object RuntimeSessionStore {
    @Volatile
    private var sharedCoordinator: ChatRuntimeCoordinator = ChatRuntimeCoordinator()

    @Volatile
    var cachedVerifiedReady: ModelAvailability.Ready? = null

    @Volatile
    var cachedHardwareSummary: String? = null

    @Synchronized
    fun getOrCreate(
        factory: () -> ChatRuntimeCoordinator = { ChatRuntimeCoordinator() },
    ): ChatRuntimeCoordinator {
        if (sharedCoordinator.isShuttingDown) {
            sharedCoordinator = factory()
            cachedVerifiedReady = null
            cachedHardwareSummary = null
        }
        return sharedCoordinator
    }

    @Synchronized
    fun installForTest(coordinator: ChatRuntimeCoordinator) {
        sharedCoordinator = coordinator
        cachedVerifiedReady = null
        cachedHardwareSummary = null
    }

    @Synchronized
    fun clearForShutdown() {
        val prev = sharedCoordinator
        cachedVerifiedReady = null
        cachedHardwareSummary = null
        prev.requestShutdown()
        prev.closeSession()
        sharedCoordinator = ChatRuntimeCoordinator()
    }
}

interface InferenceRuntime {
    val isNativeLoaded: Boolean
    fun createSession(modelDir: String, maxCtx: Int, expertCacheMb: Int, kvLastFull: Boolean, kvFormat: Int): Long
    fun createSessionWithOptions(
        modelDir: String,
        maxCtx: Int,
        expertCacheMb: Int,
        kvLastFull: Boolean,
        kvFormat: Int,
        verifiedPackageSha256Hex: String,
        progressCallback: ModelLoadProgressCallback?,
    ): Long = createSession(modelDir, maxCtx, expertCacheMb, kvLastFull, kvFormat)
    fun getSessionPackageSha256(handle: Long): String = ""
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
    fun generateChatStreamingWithTools(
        handle: Long,
        messagesJson: String,
        toolsJson: String,
        thinkingEffort: String,
        maxNewTokens: Int,
        temperature: Float,
        kvCkptPath: String,
        callback: TokenStreamCallback,
    ): String = generateChatStreaming(
        handle = handle,
        messagesJson = messagesJson,
        thinkingEffort = thinkingEffort,
        maxNewTokens = maxNewTokens,
        temperature = temperature,
        kvCkptPath = kvCkptPath,
        callback = callback,
    )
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

    override fun createSessionWithOptions(
        modelDir: String,
        maxCtx: Int,
        expertCacheMb: Int,
        kvLastFull: Boolean,
        kvFormat: Int,
        verifiedPackageSha256Hex: String,
        progressCallback: ModelLoadProgressCallback?,
    ): Long = InklingNativeBridge.createSessionWithOptions(
        modelDir = modelDir,
        maxCtx = maxCtx,
        expertCacheMb = expertCacheMb,
        kvLastFull = kvLastFull,
        kvFormat = kvFormat,
        verifiedPackageSha256Hex = verifiedPackageSha256Hex,
        progressCallback = progressCallback,
    )

    override fun getSessionPackageSha256(handle: Long): String = InklingNativeBridge.getSessionPackageSha256(handle)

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

    override fun generateChatStreamingWithTools(
        handle: Long,
        messagesJson: String,
        toolsJson: String,
        thinkingEffort: String,
        maxNewTokens: Int,
        temperature: Float,
        kvCkptPath: String,
        callback: TokenStreamCallback,
    ): String = InklingNativeBridge.generateChatStreamingWithTools(
        handle,
        messagesJson,
        toolsJson,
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
    val isShuttingDown: Boolean get() = shuttingDown
    val currentModelDir: File? get() = loadedModelDir

    @Synchronized
    fun openSession(
        modelDir: File,
        maxCtx: Int = 2048,
        expertCacheMb: Int = 512,
        kvLastFull: Boolean = true,
        kvFormat: Int = 1,
        verifiedPackageSha256Hex: String = "",
        onLoadProgress: ((stage: String, doneBytes: Long, totalBytes: Long) -> Unit)? = null,
    ): NativeSessionOpenResult {
        if (shuttingDown) return NativeSessionOpenResult(ok = false, error = "Session coordinator closed")
        if (!runtime.isNativeLoaded) {
            return NativeSessionOpenResult(ok = false, error = "Native library not loaded")
        }
        val current = loadedModelDir
        if (activeHandle != 0L && current?.absolutePath == modelDir.absolutePath) {
            return NativeSessionOpenResult(
                ok = true,
                handle = activeHandle,
                modelDir = current,
                packageSha256Hex = runtime.getSessionPackageSha256(activeHandle),
            )
        }
        closeSession()
        val cb = onLoadProgress?.let { fn ->
            ModelLoadProgressCallback { stage, doneBytes, totalBytes -> fn(stage, doneBytes, totalBytes) }
        }
        val handle = runtime.createSessionWithOptions(
            modelDir = modelDir.absolutePath,
            maxCtx = maxCtx,
            expertCacheMb = expertCacheMb,
            kvLastFull = kvLastFull,
            kvFormat = kvFormat,
            verifiedPackageSha256Hex = verifiedPackageSha256Hex,
            progressCallback = cb,
        )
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
        val pkgSha = runtime.getSessionPackageSha256(handle)
        return NativeSessionOpenResult(ok = true, handle = handle, modelDir = modelDir, packageSha256Hex = pkgSha)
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
        val wire = messages.map { (role, content) -> ChatWireMessage(role = role, content = content) }
        return generateChatStreamingWithTools(
            messages = wire,
            toolsJson = "",
            thinkingMode = thinkingMode,
            maxNewTokens = maxNewTokens,
            temperature = temperature,
            kvCkptFile = kvCkptFile,
            shouldCancel = shouldCancel,
            onDelta = onDelta,
        )
    }

    fun generateChatStreamingWithTools(
        messages: List<ChatWireMessage>,
        toolsJson: String = "",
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
        val messagesJson = MiniJson.encodeChatMessagesJson(messages)
        val deliver = onDelta
        val cb = object : TokenStreamCallback {
            override fun isCanceled(): Boolean = shuttingDown || shouldCancel()

            override fun onDelta(reasoningDelta: String, contentDelta: String, liveTokensPerSec: Double): Boolean {
                if (isCanceled()) return false
                deliver(reasoningDelta, contentDelta, liveTokensPerSec)
                return !isCanceled()
            }
        }
        val raw = if (toolsJson.isBlank()) {
            runtime.generateChatStreaming(
                handle = h,
                messagesJson = messagesJson,
                thinkingEffort = effort,
                maxNewTokens = maxNewTokens,
                temperature = temperature,
                kvCkptPath = kvCkptFile?.absolutePath.orEmpty(),
                callback = cb,
            )
        } else {
            runtime.generateChatStreamingWithTools(
                handle = h,
                messagesJson = messagesJson,
                toolsJson = toolsJson,
                thinkingEffort = effort,
                maxNewTokens = maxNewTokens,
                temperature = temperature,
                kvCkptPath = kvCkptFile?.absolutePath.orEmpty(),
                callback = cb,
            )
        }
        return parseGenerateResult(raw)
    }

    @Suppress("UNCHECKED_CAST")
    private fun parseGenerateResult(raw: String): NativeGenerateResult {
        val obj = runCatching { MiniJson.parseObject(raw) }.getOrNull()
            ?: return NativeGenerateResult(finishReason = "error", error = "Malformed native stats JSON")
        val parsedToolCalls = (obj["tool_calls"] as? List<*>)
            ?.mapNotNull { entry ->
                val map = entry as? Map<String, Any?> ?: return@mapNotNull null
                val name = (map["name"] as? String)?.trim().orEmpty()
                if (name.isEmpty()) return@mapNotNull null
                NativeToolCall(
                    id = (map["id"] as? String)?.ifBlank { null } ?: "call_${name}",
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
            kvLastFull = obj["kv_last_full"] as? Boolean ?: true,
            kvFormat = (obj["kv_format"] as? String) ?: "fp8",
            backend = (obj["backend"] as? String).orEmpty(),
            device = (obj["device"] as? String).orEmpty(),
            expertCacheHits = (obj["expert_cache_hits"] as? Number)?.toLong() ?: 0L,
            expertCacheMisses = (obj["expert_cache_misses"] as? Number)?.toLong() ?: 0L,
            expertDiskReadBytes = (obj["expert_disk_read_bytes"] as? Number)?.toLong() ?: 0L,
            stageEmbedMs = (obj["stage_embed_ms"] as? Number)?.toDouble() ?: 0.0,
            stageDenseMs = (obj["stage_dense_ms"] as? Number)?.toDouble() ?: 0.0,
            stageAttnMs = (obj["stage_attn_ms"] as? Number)?.toDouble() ?: 0.0,
            stageMoeFetchMs = (obj["stage_moe_fetch_ms"] as? Number)?.toDouble() ?: 0.0,
            stageMoeUploadMs = (obj["stage_moe_upload_ms"] as? Number)?.toDouble() ?: 0.0,
            stageMoeGpuMs = (obj["stage_moe_gpu_ms"] as? Number)?.toDouble() ?: 0.0,
            stageUnembedMs = (obj["stage_unembed_ms"] as? Number)?.toDouble() ?: 0.0,
            stageMiscMs = (obj["stage_misc_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeStageEmbedMs = (obj["decode_stage_embed_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeStageDenseMs = (obj["decode_stage_dense_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeStageAttnMs = (obj["decode_stage_attn_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeStageMoeFetchMs = (obj["decode_stage_moe_fetch_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeStageMoeUploadMs = (obj["decode_stage_moe_upload_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeStageMoeGpuMs = (obj["decode_stage_moe_gpu_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeStageUnembedMs = (obj["decode_stage_unembed_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeStageMiscMs = (obj["decode_stage_misc_ms"] as? Number)?.toDouble() ?: 0.0,
            decodeExpertCacheHits = (obj["decode_expert_cache_hits"] as? Number)?.toLong() ?: 0L,
            decodeExpertCacheMisses = (obj["decode_expert_cache_misses"] as? Number)?.toLong() ?: 0L,
            decodeExpertDiskReadBytes = (obj["decode_expert_disk_read_bytes"] as? Number)?.toLong() ?: 0L,
            finishReason = (obj["finish_reason"] as? String).orEmpty(),
            toolCalls = parsedToolCalls,
            checkpointSaved = obj["checkpoint_saved"] as? Boolean ?: false,
            error = (obj["error"] as? String).orEmpty(),
        )
    }
}
