package com.atlas3d.inkling.mobile.runtime

import java.io.File
import java.io.FileOutputStream

enum class ArrayRoutingMode(val label: String) {
    AUTO("Array"),
    FAST_ONLY("Fast"),
    INKLING("Inkling"),
    HOME_BRAIN("Home");

    companion object {
        fun fromName(raw: String?): ArrayRoutingMode =
            entries.firstOrNull { it.name.equals(raw, ignoreCase = true) } ?: AUTO
    }
}

data class PinnedFastTalkerSpec(
    val id: String,
    val displayName: String,
    val fileName: String,
    val expectedBytes: Long,
    val expectedSha256Hex: String,
    val license: String,
)

/**
 * Pinned Tier 1 on-device Fast Talker GGUF specifications (strictly verified by exact size + SHA-256).
 */
object FastTalkerCatalog {
    val Qwen38Agentic08B = PinnedFastTalkerSpec(
        id = "qwen38-0.8b-agentic-q4km",
        displayName = "Qwen3.8-0.8B Agentic",
        fileName = "Qwen3.8-0.8B-Agentic-Q4_K_M.gguf",
        expectedBytes = 534_701_760L,
        expectedSha256Hex = "cedbbb931368ef490274d315cdd9f93ce7097a0faf499a3270805accb7ab3f2f",
        license = "MIT",
    )

    val Qwen35Base08B = PinnedFastTalkerSpec(
        id = "qwen35-0.8b-q4km",
        displayName = "Qwen3.5-0.8B",
        fileName = "Qwen3.5-0.8B-Q4_K_M.gguf",
        expectedBytes = 547_308_576L,
        expectedSha256Hex = "130359a03e09bf4a6112753c6a1ecfc0a64105328fdb7bceb04eea97b6990d44",
        license = "Apache-2.0",
    )

    // Official Apache-2.0 Qwen3.5-0.8B first (verified native XML tool calling across web_search + escalation).
    val Candidates: List<PinnedFastTalkerSpec> = listOf(Qwen35Base08B, Qwen38Agentic08B)

    fun detectVerified(
        roots: List<File>,
        sha256HexProvider: (File) -> String,
    ): Pair<PinnedFastTalkerSpec, File>? {
        for (root in roots) {
            if (!root.isDirectory) continue
            for (spec in Candidates) {
                val f = File(root, spec.fileName)
                if (!f.isFile || f.length() <= 0L) continue
                // Require exact SHA-256 pin match
                val actualSha = runCatching { sha256HexProvider(f) }.getOrDefault("")
                if (actualSha.equals(spec.expectedSha256Hex, ignoreCase = true)) {
                    return spec to f
                }
            }
        }
        return null
    }
}

/**
 * Tool schemas and system prompt builder for the 3-Tier Tiny Array:
 *   Tier 1 (0.8B Fast Talker) -> host web_search / Tier 2 (Inkling-2-Mini) / Tier 3 (#872 Home Brain LAN).
 */
object TinyArrayTools {
    const val TOOL_WEB_SEARCH = WebSearchTool.TOOL_NAME
    const val TOOL_ESCALATE_INKLING = "escalate_to_inkling"
    const val TOOL_ESCALATE_HOME_BRAIN = "escalate_to_home_brain"

    fun buildToolsSchemaJson(
        webSearchEnabled: Boolean,
        inklingAvailable: Boolean,
        homeBrainAvailable: Boolean,
    ): String {
        val entries = mutableListOf<String>()
        if (webSearchEnabled) {
            entries.add(
                """{"type":"function","function":{"name":"$TOOL_WEB_SEARCH","description":"Search Wikipedia and news for recent events, sports results, or live facts.","parameters":{"type":"object","properties":{"query":{"type":"string","description":"Concise search query including year when relevant"}},"required":["query"]}}}"""
            )
        }
        if (inklingAvailable) {
            entries.add(
                """{"type":"function","function":{"name":"$TOOL_ESCALATE_INKLING","description":"Escalate hard multi-step reasoning, complex math, coding, or deep analysis to the larger on-device Inkling-2-Mini model.","parameters":{"type":"object","properties":{"reason":{"type":"string","description":"Short reason (max 12 words)"}},"required":["reason"]}}}"""
            )
        }
        if (homeBrainAvailable) {
            entries.add(
                """{"type":"function","function":{"name":"$TOOL_ESCALATE_HOME_BRAIN","description":"Escalate heavy research, long coding, or expert analysis to the local LAN Home Brain server.","parameters":{"type":"object","properties":{"reason":{"type":"string","description":"Short reason (max 12 words)"}},"required":["reason"]}}}"""
            )
        }
        if (entries.isEmpty()) return ""
        return "[${entries.joinToString(",")}]"
    }

    fun buildFastTalkerSystemPrompt(
        localDateIso: String,
        webSearchEnabled: Boolean,
        inklingAvailable: Boolean,
        homeBrainAvailable: Boolean,
    ): String = buildString {
        append("You are Atlas Fast Talker (Tier 1 on-device assistant). Today is ").append(localDateIso).append(". ")
        append("Keep reasoning very brief (1-2 short sentences) and reply concisely. ")
        append("Answer simple chat and general knowledge directly. ")
        if (webSearchEnabled) {
            append("For recent events, sports winners, current news, or facts after your cutoff, call `")
            append(TOOL_WEB_SEARCH)
            append("` with a specific query (resolve relative dates like 'last year' using today's date), then answer concisely from the returned results. ")
        }
        if (inklingAvailable) {
            append("For hard multi-step reasoning, proofs, complex code, or when asked to escalate to Inkling, call `")
            append(TOOL_ESCALATE_INKLING)
            append("` with a brief reason. ")
        }
        if (homeBrainAvailable) {
            append("When asked to use the home server / Home Brain or for heavy server-class tasks, call `")
            append(TOOL_ESCALATE_HOME_BRAIN)
            append("` with a brief reason. ")
        }
    }.trim()

    fun extractReasonFromArguments(argumentsJson: String): String {
        val parsed = runCatching { MiniJson.parseObject(argumentsJson.trim()) }.getOrNull() ?: return ""
        return ((parsed["reason"] as? String) ?: (parsed["context"] as? String)).orEmpty().trim().take(160)
    }
}

data class HomeBrainConfig(
    val baseUrl: String = "",
    val routingMode: ArrayRoutingMode = ArrayRoutingMode.AUTO,
)

class HomeBrainConfigStore(private val file: File) {
    @Synchronized
    fun load(): HomeBrainConfig {
        if (!file.isFile) return HomeBrainConfig()
        return runCatching {
            val obj = MiniJson.parseObject(file.readText(Charsets.UTF_8))
            HomeBrainConfig(
                baseUrl = (obj["baseUrl"] as? String).orEmpty().trim(),
                routingMode = ArrayRoutingMode.fromName(obj["routingMode"] as? String),
            )
        }.getOrDefault(HomeBrainConfig())
    }

    @Synchronized
    fun save(config: HomeBrainConfig) {
        val parent = file.parentFile
        if (parent != null && !parent.exists()) parent.mkdirs()
        val json = buildString {
            append("{\"schema\":1,\"baseUrl\":")
            MiniJson.appendString(this, config.baseUrl.trim())
            append(",\"routingMode\":")
            MiniJson.appendString(this, config.routingMode.name)
            append('}')
        }
        val tmp = File(parent ?: File("."), "${file.name}.tmp.${System.nanoTime()}")
        FileOutputStream(tmp).use { fos ->
            fos.write(json.toByteArray(Charsets.UTF_8))
            fos.flush()
            runCatching { fos.fd.sync() }
        }
        if (!tmp.renameTo(file)) {
            tmp.copyTo(file, overwrite = true)
            tmp.delete()
        }
    }
}
