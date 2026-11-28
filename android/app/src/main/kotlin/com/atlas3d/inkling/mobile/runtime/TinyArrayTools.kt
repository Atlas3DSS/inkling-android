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
                """{"type":"function","function":{"name":"$TOOL_ESCALATE_INKLING","description":"Escalate mathematics, proofs, derivations, formal logic, coding, multi-step reasoning, or follow-ups asking for a deeper or mathematical answer to the larger on-device Inkling-2-Mini model.","parameters":{"type":"object","properties":{"reason":{"type":"string","description":"Short reason (max 12 words)"}},"required":["reason"]}}}"""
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
        append("Keep reasoning very brief (1-2 short sentences), reply concisely, and never repeat sentences. ")
        append("Answer simple chat and general knowledge directly. ")
        if (webSearchEnabled) {
            append("For recent events, sports winners, current news, or facts after your cutoff, call `")
            append(TOOL_WEB_SEARCH)
            append("` with a specific query (resolve relative dates like 'last year' using today's date), then answer concisely from the returned results. ")
        }
        if (inklingAvailable) {
            append("For mathematics, mathematical answers, proofs, derivations, formal logic, complex code, hard multi-step reasoning, or when asked to escalate to Inkling, ALWAYS call `")
            append(TOOL_ESCALATE_INKLING)
            append("` with a brief reason instead of guessing. ")
        }
        if (homeBrainAvailable) {
            append("When asked to use the home server / Home Brain or for heavy server-class tasks, call `")
            append(TOOL_ESCALATE_HOME_BRAIN)
            append("` with a brief reason. ")
        }
    }.trim()

    private val explicitInklingRegex = Regex(
        """\b(escalate\s+to\s+inkling|ask\s+inkling|use\s+inkling|hand\s+off\s+to\s+inkling)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val deepMathOrProofRegex = Regex(
        """\b(mathematical\s+(answer|reason|explanation|proof|argument|formulation|analysis|model|derivation|basis|perspective|framework)|mathematically|formal\s+proof|prove\s+that|prove\s+why|prove\s+it|rigorous\s+(proof|answer|explanation)|derive\s+|derivation|theorem|lemma|corollary|eigenvalue|differential\s+equation|integral\s+of|big[- ]o\s+complexity|bayesian\s+derivation|quantum\s+field|information[- ]theoretic|g[oö]del)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val codingTaskRegex = Regex(
        """\b(write|implement|refactor|debug|optimize)\b.{0,40}\b(python|kotlin|java|c\+\+|rust|typescript|javascript|sql|cuda|shader|algorithm|function|class|script|module)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val proseEscalateInklingRegex = Regex(
        """(`?escalate_to_inkling`?|\b(?:will|should|need\s+to|must|going\s+to|let\s+me)\s+(?:call|use|invoke|trigger|escalate\s+to)\s+`?(?:escalate_to_inkling|inkling(?:-2-mini)?)`?|\bescalating\s+to\s+inkling\b)""",
        RegexOption.IGNORE_CASE,
    )
    private val proseEscalateHomeRegex = Regex(
        """(`?escalate_to_home_brain`?|\b(?:will|should|need\s+to|must|going\s+to|let\s+me)\s+(?:call|use|invoke|trigger|escalate\s+to)\s+`?(?:escalate_to_home_brain|home\s*brain)`?|\bescalating\s+to\s+home\s*brain\b)""",
        RegexOption.IGNORE_CASE,
    )

    /**
     * Conservative pre-routing check for Auto mode when Tier 2 (Inkling-2-Mini) is ready.
     * Keeps simple chat, simple arithmetic, and live web-search questions on Fast 0.8B while
     * immediately routing explicit Inkling requests, mathematical/proof follow-ups, and coding tasks.
     */
    fun detectAutoEscalateToInklingReason(userPrompt: String): String? {
        val trimmed = userPrompt.trim()
        if (trimmed.isEmpty()) return null
        if (explicitInklingRegex.containsMatchIn(trimmed)) return "user requested Inkling"
        if (deepMathOrProofRegex.containsMatchIn(trimmed)) return "mathematical / formal reasoning"
        if (codingTaskRegex.containsMatchIn(trimmed)) return "code generation / debugging"
        return null
    }

    /**
     * Safety-net interceptor: catches when Fast 0.8B narrates calling `escalate_to_inkling` or
     * `escalate_to_home_brain` in plain prose instead of emitting a structured tool_call.
     */
    fun detectProseEscalationIntent(
        text: String,
        allowInkling: Boolean,
        allowHome: Boolean,
    ): Pair<String, String>? {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return null
        if (allowHome && proseEscalateHomeRegex.containsMatchIn(trimmed)) {
            return "home" to "Fast 0.8B requested Home Brain handoff"
        }
        if (allowInkling && proseEscalateInklingRegex.containsMatchIn(trimmed)) {
            return "inkling" to "Fast 0.8B requested Inkling handoff"
        }
        return null
    }

    /**
     * Removes meta sentences where 0.8B talks about calling escalation tools, leaving any
     * genuinely readable quick-take sentences intact for the preview card.
     */
    fun stripEscalationMetaProse(text: String): String {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return ""
        val kept = trimmed.split(Regex("(?<=[.!?])\\s+|\\n+"))
            .map { it.trim() }
            .filter { sentence ->
                sentence.isNotEmpty() &&
                    !proseEscalateInklingRegex.containsMatchIn(sentence) &&
                    !proseEscalateHomeRegex.containsMatchIn(sentence)
            }
        return kept.joinToString(" ").trim()
    }

    /**
     * System prompt for a fast, concise quick-take preview streamed by Tier 1 (0.8B) so the user
     * has an immediate readable summary while Tier 2 (Inkling-2-Mini) prepares the deep answer.
     */
    fun buildFastPreviewSystemPrompt(localDateIso: String, targetLabel: String): String =
        "You are Atlas Fast Talker. Today is $localDateIso. Give a concise 2-sentence plain-English overview (no speculation or jargon) the user can read immediately while $targetLabel prepares the full detailed answer. Never repeat sentences and never mention tools or escalation."

    /**
     * Formats a concise readable quick-take fallback from retrieved web search snippets when
     * Fast 0.8B escalates immediately after web_search without writing preview prose.
     */
    fun summarizeWebNotesForPreview(webNotes: List<String>, maxChars: Int = 340): String {
        if (webNotes.isEmpty()) return ""
        val lines = webNotes.joinToString("\n")
            .lineSequence()
            .map { it.trim() }
            .filter { it.isNotEmpty() && !it.startsWith("Web search results", ignoreCase = true) && !it.startsWith("URL:", ignoreCase = true) }
            .take(3)
            .toList()
        if (lines.isEmpty()) return ""
        val joined = lines.joinToString("\n")
        return if (joined.length > maxChars) joined.take(maxChars - 1).trimEnd() + "…" else joined
    }

    /**
     * Detects verbatim sentence/phrase repetition loops in generated text (>=28-char block
     * appearing 3+ times, or >=18-char block repeated 3x consecutively at the tail).
     */
    fun detectRepetitionLoop(text: String): Boolean {
        val norm = text.replace(Regex("\\s+"), " ").trim()
        if (norm.length < 72) return false
        val window = if (norm.length > 1200) norm.substring(norm.length - 1200) else norm
        val sentences = window.split(Regex("(?<=[.!?])\\s+|\\n+"))
            .map { it.trim() }
            .filter { it.length >= 24 }
        if (sentences.size >= 3) {
            val counts = HashMap<String, Int>()
            for (s in sentences) {
                val c = (counts[s] ?: 0) + 1
                if (c >= 3) return true
                counts[s] = c
            }
        }
        // Fallback sliding check for unpunctuated verbatim loops at the tail
        val tail = if (norm.length > 600) norm.substring(norm.length - 600) else norm
        val n = tail.length
        val maxPeriod = minOf(220, n / 3)
        for (p in 24..maxPeriod) {
            val a = tail.substring(n - p, n)
            val b = tail.substring(n - 2 * p, n - p)
            val c = tail.substring(n - 3 * p, n - 2 * p)
            if (a == b && b == c) return true
        }
        return false
    }

    /**
     * Removes consecutive repeated paragraphs/sentences when Tier 1 cannot escalate (e.g. Fast-only mode).
     */
    fun stripTrailingRepetition(text: String): String {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return trimmed
        val sentences = trimmed.split(Regex("(?<=[.!?])\\s+"))
        val kept = mutableListOf<String>()
        val seenCounts = HashMap<String, Int>()
        for (s in sentences) {
            val key = s.replace(Regex("\\s+"), " ").trim()
            if (key.isEmpty()) continue
            val count = seenCounts[key] ?: 0
            if (key.length >= 24 && count >= 1) {
                // Stop once verbatim sentence repetition begins
                if (kept.isNotEmpty()) break
            }
            seenCounts[key] = count + 1
            kept.add(s.trim())
        }
        return kept.joinToString(" ").ifBlank { trimmed }
    }

    fun extractReasonFromArguments(argumentsJson: String): String {
        val parsed = runCatching { MiniJson.parseObject(argumentsJson.trim()) }.getOrNull() ?: return ""
        return ((parsed["reason"] as? String) ?: (parsed["context"] as? String)).orEmpty().trim().take(160)
    }
}

data class HomeBrainConfig(
    val baseUrl: String = "",
    val routingMode: ArrayRoutingMode = ArrayRoutingMode.AUTO,
    val voltronMeshEnabled: Boolean = false,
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
                voltronMeshEnabled = (obj["voltronMeshEnabled"] as? Boolean) ?: false,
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
            append(",\"voltronMeshEnabled\":").append(config.voltronMeshEnabled)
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
