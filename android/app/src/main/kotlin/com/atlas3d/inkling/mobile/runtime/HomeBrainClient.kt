package com.atlas3d.inkling.mobile.runtime

import com.atlas3d.inkling.mobile.data.ThinkingMode
import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URI
import java.net.URL

data class HomeBrainHealth(
    val reachable: Boolean,
    val baseUrl: String,
    val modelId: String = "",
    val rttMs: Double = 0.0,
    val error: String = "",
)

data class HomeBrainStreamResult(
    val ok: Boolean,
    val content: String = "",
    val reasoning: String = "",
    val modelId: String = "",
    val promptTokens: Int = 0,
    val cachedPromptTokens: Int = 0,
    val completionTokens: Int = 0,
    val firstTokenTtftMs: Double = 0.0,
    val totalMs: Double = 0.0,
    val achievedTokPerSec: Double = 0.0,
    val finishReason: String = "",
    val error: String = "",
)

data class HomeBrainPrewarmResult(
    val ok: Boolean,
    val rttMs: Double = 0.0,
    val cachedTokens: Int = 0,
    val error: String = "",
)

/**
 * Tier 3 `#872` Local LAN Home Brain client talking to a user-configured `ingine-serve` / OpenAI-compatible
 * endpoint on the local network (empty by default, zero Atlas cloud servers).
 *
 * Uses `reasoning_effort="none"` when Thinking is Off (per verified #872 `ingine-serve` behavior),
 * parses both `delta.content` and `delta.reasoning_content`, supports endpointing pre-warm
 * (`POST /v1/atlas/prewarm`) and exact prefix-locked continuation (`continue_final_message=true`
 * + `atlas_assistant_prefix`), and timestamps true phone-side first-token latency.
 */
class HomeBrainClient(
    private val connectTimeoutMs: Int = 3_000,
    private val readTimeoutMs: Int = 30_000,
) {
    fun normalizeBaseUrl(raw: String): String {
        val trimmed = raw.trim().trimEnd('/')
        if (trimmed.isEmpty()) return ""
        return if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
            trimmed
        } else {
            "http://$trimmed"
        }
    }

    /**
     * Restricts default LAN endpoints to private RFC1918 / loopback / link-local / `.local` addresses
     * to uphold the zero-cloud local-first architecture unless explicitly overridden.
     */
    fun isLocalLanUrl(rawUrl: String): Boolean {
        val norm = normalizeBaseUrl(rawUrl)
        if (norm.isEmpty()) return false
        val host = runCatching { URI(norm).host?.lowercase().orEmpty() }.getOrDefault("")
        if (host.isEmpty()) return false
        return host == "localhost" ||
            host == "127.0.0.1" ||
            host.endsWith(".local") ||
            host.endsWith(".lan") ||
            host.startsWith("192.168.") ||
            host.startsWith("10.") ||
            host.startsWith("169.254.") ||
            Regex("^172\\.(1[6-9]|2[0-9]|3[0-1])\\.").containsMatchIn(host)
    }

    @Suppress("UNCHECKED_CAST")
    fun checkHealth(rawBaseUrl: String): HomeBrainHealth {
        val base = normalizeBaseUrl(rawBaseUrl)
        if (base.isEmpty()) {
            return HomeBrainHealth(reachable = false, baseUrl = "", error = "No Home Brain URL configured")
        }
        val t0 = System.nanoTime()
        return runCatching {
            val conn = (URL("$base/health").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = connectTimeoutMs
                readTimeout = connectTimeoutMs
            }
            try {
                val code = conn.responseCode
                val body = conn.inputStream.bufferedReader(Charsets.UTF_8).readText()
                val rttMs = (System.nanoTime() - t0) / 1_000_000.0
                if (code !in 200..299) {
                    return@runCatching HomeBrainHealth(false, base, rttMs = rttMs, error = "HTTP $code")
                }
                val parsed = runCatching { MiniJson.parseObject(body) }.getOrNull()
                val modelFromHealth = (parsed?.get("model") as? String).orEmpty()
                val modelId = modelFromHealth.ifBlank { fetchFirstModelId(base) }
                HomeBrainHealth(reachable = true, baseUrl = base, modelId = modelId.ifBlank { "default" }, rttMs = rttMs)
            } finally {
                conn.disconnect()
            }
        }.getOrElse { ex ->
            HomeBrainHealth(
                reachable = false,
                baseUrl = base,
                rttMs = (System.nanoTime() - t0) / 1_000_000.0,
                error = ex.message ?: "Unreachable",
            )
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun fetchFirstModelId(base: String): String = runCatching {
        val conn = (URL("$base/v1/models").openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = connectTimeoutMs
            readTimeout = connectTimeoutMs
        }
        try {
            if (conn.responseCode !in 200..299) return@runCatching ""
            val body = conn.inputStream.bufferedReader(Charsets.UTF_8).readText()
            val obj = MiniJson.parseObject(body)
            val data = obj["data"] as? List<*> ?: return@runCatching ""
            val first = data.firstOrNull() as? Map<String, Any?> ?: return@runCatching ""
            (first["id"] as? String).orEmpty()
        } finally {
            conn.disconnect()
        }
    }.getOrDefault("")

    /**
     * Endpointing Pre-Warm (`T = -600 ms -> 0 ms`): pushes partial user utterance + session prefix
     * to the local LAN Home Brain while the user is still typing/speaking so KV prefill overlaps
     * human endpointing. Strictly local-LAN-only and fail-silent if server lacks `/v1/atlas/prewarm`.
     */
    fun prewarmSession(
        rawBaseUrl: String,
        sessionId: String,
        messages: List<ChatWireMessage>,
        partialUserText: String,
        modelIdHint: String = "",
    ): HomeBrainPrewarmResult {
        val base = normalizeBaseUrl(rawBaseUrl)
        if (base.isEmpty() || !isLocalLanUrl(base)) {
            return HomeBrainPrewarmResult(ok = false, error = "Non-LAN or empty URL blocked")
        }
        val payload = buildString {
            append("{\"session_id\":")
            MiniJson.appendString(this, sessionId)
            append(",\"model\":")
            MiniJson.appendString(this, modelIdHint.ifBlank { "inkling-2-mini" })
            append(",\"messages\":")
            append(MiniJson.encodeChatMessagesJson(messages))
            append(",\"partial_user_text\":")
            MiniJson.appendString(this, partialUserText)
            append('}')
        }
        val t0 = System.nanoTime()
        return runCatching {
            val conn = (URL("$base/v1/atlas/prewarm").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 800
                readTimeout = 1_500
                setRequestProperty("Content-Type", "application/json")
            }
            try {
                conn.outputStream.use { it.write(payload.toByteArray(Charsets.UTF_8)) }
                val code = conn.responseCode
                val rttMs = (System.nanoTime() - t0) / 1_000_000.0
                if (code !in 200..299) {
                    return@runCatching HomeBrainPrewarmResult(ok = false, rttMs = rttMs, error = "HTTP $code")
                }
                val body = runCatching { conn.inputStream.bufferedReader(Charsets.UTF_8).readText() }.getOrDefault("")
                val obj = runCatching { MiniJson.parseObject(body) }.getOrNull()
                val cached = (obj?.get("cached_tokens") as? Number)?.toInt() ?: 0
                HomeBrainPrewarmResult(ok = true, rttMs = rttMs, cachedTokens = cached)
            } finally {
                conn.disconnect()
            }
        }.getOrElse { ex ->
            HomeBrainPrewarmResult(
                ok = false,
                rttMs = (System.nanoTime() - t0) / 1_000_000.0,
                error = ex.message ?: "Prewarm failed",
            )
        }
    }

    @Suppress("UNCHECKED_CAST")
    fun streamChat(
        rawBaseUrl: String,
        messages: List<ChatWireMessage>,
        thinkingMode: ThinkingMode,
        modelIdHint: String = "",
        maxTokens: Int = 768,
        assistantPrefix: String = "",
        sessionId: String = "",
        shouldCancel: () -> Boolean = { false },
        onRegisterAbortHook: ((() -> Unit) -> Unit)? = null,
        onDelta: (reasoningDelta: String, contentDelta: String, liveTokPerSec: Double) -> Unit,
    ): HomeBrainStreamResult {
        val base = normalizeBaseUrl(rawBaseUrl)
        if (base.isEmpty()) {
            return HomeBrainStreamResult(ok = false, error = "Home Brain LAN URL is not configured")
        }
        if (!isLocalLanUrl(base)) {
            return HomeBrainStreamResult(ok = false, error = "Home Brain only permits local LAN URLs (192.168.x.x / 10.x.x.x / 172.16-31.x.x / .local)")
        }

        val modelId = modelIdHint.ifBlank { fetchFirstModelId(base) }.ifBlank { "inkling-2-mini" }
        val effort = when (thinkingMode) {
            ThinkingMode.OFF -> "none"
            ThinkingMode.LOW -> "low"
            ThinkingMode.MEDIUM -> "medium"
        }
        val enableThinking = (thinkingMode != ThinkingMode.OFF)
        val hasPrefix = assistantPrefix.isNotBlank()
        val wireMessages = if (hasPrefix) {
            messages + ChatWireMessage(role = "assistant", content = assistantPrefix)
        } else {
            messages
        }

        val payload = buildString {
            append("{\"model\":")
            MiniJson.appendString(this, modelId)
            append(",\"messages\":")
            append(MiniJson.encodeChatMessagesJson(wireMessages))
            append(",\"stream\":true,\"stream_options\":{\"include_usage\":true}")
            append(",\"temperature\":0.0,\"max_tokens\":").append(maxTokens)
            append(",\"enable_thinking\":").append(enableThinking)
            append(",\"reasoning_effort\":")
            MiniJson.appendString(this, effort)
            if (sessionId.isNotBlank()) {
                append(",\"atlas_session_id\":")
                MiniJson.appendString(this, sessionId)
            }
            if (hasPrefix) {
                append(",\"continue_final_message\":true,\"add_generation_prompt\":false")
                append(",\"atlas_assistant_prefix\":")
                MiniJson.appendString(this, assistantPrefix)
            }
            append('}')
        }

        val tStart = System.nanoTime()
        var tFirstTok = 0L
        val contentBuf = StringBuilder()
        val reasoningBuf = StringBuilder()
        var promptTokens = 0
        var cachedTokens = 0
        var completionTokens = 0
        var streamedChunks = 0
        var finishReason = "stop"

        val conn = (URL("$base/v1/chat/completions").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = connectTimeoutMs
            readTimeout = readTimeoutMs
            setRequestProperty("Content-Type", "application/json")
            setRequestProperty("Accept", "text/event-stream")
            setRequestProperty("Connection", "close")
        }
        onRegisterAbortHook?.invoke { runCatching { conn.disconnect() } }
        try {
            if (shouldCancel()) {
                return HomeBrainStreamResult(ok = false, finishReason = "canceled", error = "canceled")
            }
            conn.outputStream.use { it.write(payload.toByteArray(Charsets.UTF_8)) }
            val code = conn.responseCode
            if (shouldCancel()) {
                return HomeBrainStreamResult(ok = false, finishReason = "canceled", error = "canceled")
            }
            if (code !in 200..299) {
                val errBody = runCatching {
                    (conn.errorStream ?: conn.inputStream).bufferedReader(Charsets.UTF_8).readText().take(240)
                }.getOrDefault("")
                return HomeBrainStreamResult(ok = false, error = "Home Brain HTTP $code: $errBody")
            }

            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                while (true) {
                    if (shouldCancel()) {
                        finishReason = "canceled"
                        break
                    }
                    val line = reader.readLine() ?: break
                    if (shouldCancel()) {
                        finishReason = "canceled"
                        break
                    }
                    if (!line.startsWith("data:")) continue
                    val data = line.removePrefix("data:").trim()
                    if (data.isEmpty() || data == "[DONE]") continue
                    val evt = runCatching { MiniJson.parseObject(data) }.getOrNull() ?: continue

                    (evt["usage"] as? Map<String, Any?>)?.let { usage ->
                        promptTokens = (usage["prompt_tokens"] as? Number)?.toInt() ?: promptTokens
                        completionTokens = (usage["completion_tokens"] as? Number)?.toInt() ?: completionTokens
                        val ptd = usage["prompt_tokens_details"] as? Map<String, Any?>
                        cachedTokens = (ptd?.get("cached_tokens") as? Number)?.toInt() ?: cachedTokens
                    }

                    val choices = evt["choices"] as? List<*> ?: continue
                    val c0 = choices.firstOrNull() as? Map<String, Any?> ?: continue
                    (c0["finish_reason"] as? String)?.takeIf { it.isNotBlank() }?.let { finishReason = it }
                    val delta = c0["delta"] as? Map<String, Any?> ?: continue
                    val rDelta = (delta["reasoning_content"] as? String).orEmpty()
                    val cDelta = (delta["content"] as? String).orEmpty()
                    if (rDelta.isNotEmpty() || cDelta.isNotEmpty()) {
                        val now = System.nanoTime()
                        if (tFirstTok == 0L) tFirstTok = now
                        if (rDelta.isNotEmpty()) reasoningBuf.append(rDelta)
                        if (cDelta.isNotEmpty()) contentBuf.append(cDelta)
                        streamedChunks++
                        val elapsedSec = ((now - tFirstTok).coerceAtLeast(1_000_000L)) / 1_000_000_000.0
                        val estTokS = if (streamedChunks > 1) streamedChunks / elapsedSec else 0.0
                        onDelta(rDelta, cDelta, estTokS)
                    }
                }
            }

            val tEnd = System.nanoTime()
            val totalMs = (tEnd - tStart) / 1_000_000.0
            val ttftMs = if (tFirstTok > 0L) (tFirstTok - tStart) / 1_000_000.0 else totalMs
            val effectiveCompTokens = if (completionTokens > 0) completionTokens else streamedChunks
            val genMs = if (tFirstTok > 0L) ((tEnd - tFirstTok) / 1_000_000.0).coerceAtLeast(1.0) else totalMs.coerceAtLeast(1.0)
            val achievedTokS = if (effectiveCompTokens > 0) effectiveCompTokens * 1000.0 / genMs else 0.0

            return HomeBrainStreamResult(
                ok = finishReason != "error",
                content = contentBuf.toString(),
                reasoning = reasoningBuf.toString(),
                modelId = modelId,
                promptTokens = promptTokens,
                cachedPromptTokens = cachedTokens,
                completionTokens = effectiveCompTokens,
                firstTokenTtftMs = ttftMs,
                totalMs = totalMs,
                achievedTokPerSec = achievedTokS,
                finishReason = finishReason,
            )
        } catch (ex: Exception) {
            if (shouldCancel()) {
                return HomeBrainStreamResult(ok = false, finishReason = "canceled", error = "canceled")
            }
            return HomeBrainStreamResult(
                ok = false,
                error = ex.message ?: "Home Brain LAN request failed",
                finishReason = "error",
            )
        } finally {
            conn.disconnect()
        }
    }
}
