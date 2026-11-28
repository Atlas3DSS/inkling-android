package com.atlas3d.inkling.mobile.runtime

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.roundToLong

enum class HybridTurnPath(val wireLabel: String) {
    FAST_PATH_DIRECT("fast_path_direct"),
    BRIDGE_CLAUSE1_PREFIX_LOCKED("bridge_clause1_prefix_locked"),
    FALLBACK_DIRECT_NO_CLAUSE1("fallback_direct_no_clause1"),
    FALLBACK_LOCAL("fallback_local"),
}

private enum class RaceWinner {
    UNDECIDED,
    FAST_PATH,
    BRIDGE_PATH,
}

data class HybridTurnTelemetry(
    val path: HybridTurnPath,
    val raceWindowMs: Long,
    val prewarmed: Boolean,
    val brainProbeFirstContentMs: Double = 0.0,
    val clause1StartMs: Double = 0.0,
    val clause1DoneMs: Double = 0.0,
    val clause1Tokens: Int = 0,
    val clause1Words: Int = 0,
    val clause1FinishReason: String = "",
    /** Modeled speech duration at 2.7 words/s (not measured audio playback). */
    val modeledTtsRunwayMs: Long = 0L,
    /** Client-side HTTP request-to-first-nonblank-content TTFT of continuation request (not audible gap). */
    val continuationRequestTtftMs: Double = 0.0,
    /** Modeled margin = modeledTtsRunwayMs - continuationRequestTtftMs (not measured audio timing). */
    val modeledRunwayMarginMs: Long = 0L,
    val fillerDetected: Boolean = false,
    val overlapStrippedChars: Int = 0,
    val brainCompletionTokens: Int = 0,
    val brainTokPerSec: Double = 0.0,
    val cachedPromptTokens: Int = 0,
    val modelId: String = "",
)

data class HybridClause1Result(
    val ok: Boolean,
    val text: String = "",
    val generatedTokens: Int = 0,
    val decodeTokPerSec: Double = 0.0,
    val finishReason: String = "stop",
    val error: String = "",
)

data class HybridTurnResult(
    val ok: Boolean,
    val fullContent: String = "",
    val reasoning: String = "",
    val clause1Text: String = "",
    val continuationText: String = "",
    val telemetry: HybridTurnTelemetry,
    val finishReason: String = "stop",
    val error: String = "",
)

/**
 * Step 1 Zero-Filler Hybrid Orchestrator (#872 / #914 / #933):
 *
 * Protocol invariants enforced:
 *   1. Single atomic winner ([RaceWinner]) arbitrated on an absolute monotonic deadline
 *      (`t0Ns + raceWindowMs * 1_000_000`) and first non-blank visible content (`any { !it.isWhitespace() }`)
 *      BEFORE any UI publish. Reasoning-only and whitespace-only deltas never win the fast-path race.
 *   2. Immediate active cancellation (`abortProbe()`) of any blocked probe HTTP socket the instant
 *      `BRIDGE_PATH` claims the race window.
 *   3. Prefix-locked handoff is strictly gated on a valid, non-empty, filler-free local Clause 1
 *      AND actual visible non-blank continuation content from the Home Brain.
 *   4. Streaming prefix-echo deduplication buffers ambiguous partial prefixes split across small
 *      SSE deltas until either full echo is stripped or divergence is confirmed, preventing duplicate
 *      text flashes in the UI.
 */
object ZeroFillerHybridOrchestrator {

    const val DEFAULT_LAN_RACE_WINDOW_MS: Long = 180L
    const val DEFAULT_WAN_RACE_WINDOW_MS: Long = 250L
    const val CLAUSE1_MAX_TOKENS: Int = 48
    const val CLAUSE1_MAX_WORDS: Int = 34
    const val MIN_TAIL_OVERLAP_CHARS: Int = 12
    const val TTS_NATURAL_WORDS_PER_SEC: Double = 2.7

    private val leadingFillerRegex = Regex(
        """^(?:(?:um+|uh+|ah+|er+|hmm+|well|okay|ok|alright|sure|certainly|absolutely|good question|great question|let me think|hold on|one moment|just a moment|just a second|give me a second|hang on|please wait|thinking|let me check|let me look into that|i will escalate|i'll escalate|escalating)[,!.;:\s—-]+)+""",
        RegexOption.IGNORE_CASE,
    )

    private val bannedFillerDetectRegex = Regex(
        """\b(?:um+|uh+|ah+|hmm+|let me think|hold on|one moment|give me a second|hang on|please wait|escalate_to_inkling|escalate_to_home_brain|i will escalate)\b""",
        RegexOption.IGNORE_CASE,
    )

    fun buildClause1SystemPrompt(todayIso: String, ledgerContext: String = ""): String = buildString {
        append("Today is ").append(todayIso).append(". ")
        append("You are Atlas Inkling's instant opening-clause engine. ")
        append("Write STRICTLY ONE crisp, substantive opening sentence (14 to 22 words) that directly frames the user's question or states the key verified premise, ending with a period. ")
        append("A deeper reasoning stage will immediately continue your exact paragraph from the next sentence—so DO NOT summarize the whole answer, DO NOT guess final calculations, and NEVER use filler or stalling phrases ('um', 'ah', 'well', 'let me think', 'hold on', 'sure', 'great question', 'escalating'). ")
        append("Sound immediately knowledgeable, direct, and natural.")
        if (ledgerContext.isNotBlank()) {
            append("\nVerified local context:\n").append(ledgerContext.take(600))
        }
    }

    fun containsBannedFiller(text: String): Boolean =
        bannedFillerDetectRegex.containsMatchIn(text)

    fun sanitizeZeroFiller(raw: String): String {
        var s = TinyArrayTools.stripEscalationMetaProse(raw).trim()
        s = leadingFillerRegex.replace(s, "").trim()
        s = s.trimStart(',', ';', ':', '-', '—', ' ')
        if (s.isNotEmpty() && s[0].isLowerCase()) {
            s = s[0].uppercaseChar() + s.substring(1)
        }
        return s
    }

    /**
     * Extracts a genuine complete opening sentence ending at real sentence punctuation (`.`, `!`, `?`).
     * Never fabricates trailing punctuation or accepts truncated mid-clause `finish=length` fragments;
     * returns `""` when no complete opening boundary exists so the orchestrator falls back cleanly
     * to direct empty-prefix Home Brain continuation.
     */
    fun sliceCleanClause1(raw: String, maxWords: Int = CLAUSE1_MAX_WORDS): String {
        val clean = sanitizeZeroFiller(raw).replace(Regex("\\s+"), " ").trim()
        if (clean.isEmpty()) return ""
        val sentenceEnd = Regex("""[.!?](?:\s|$)""").findAll(clean)
            .firstOrNull { m ->
                val prefix = clean.substring(0, m.range.first + 1)
                countWords(prefix) in 5..maxWords
            }
        if (sentenceEnd != null) {
            return clean.substring(0, sentenceEnd.range.first + 1).trim()
        }
        return ""
    }

    fun hasCompleteOpeningBoundary(text: String): Boolean {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return false
        val last = trimmed.last()
        return (last == '.' || last == '!' || last == '?') && countWords(trimmed) >= 5
    }

    fun countWords(text: String): Int =
        text.trim().split(Regex("\\s+")).count { it.isNotEmpty() }

    /**
     * Modeled spoken duration (ms) at 2.7 words/s; not a measured audio playback timestamp.
     */
    fun estimateModeledTtsRunwayMs(clause1Text: String): Long {
        val words = countWords(clause1Text)
        if (words <= 0) return 0L
        return ((words.toDouble() / TTS_NATURAL_WORDS_PER_SEC) * 1000.0).roundToLong()
    }

    /**
     * Returns true while [rawContinuation] (ignoring leading whitespace) is still a strict prefix
     * of [clause1] OR a strict prefix of any tail suffix of [clause1] eligible for overlap stripping
     * (>= [MIN_TAIL_OVERLAP_CHARS] chars), preventing split-delta full or tail echoes from flashing.
     */
    fun isPendingSplitPrefixEcho(clause1: String, rawContinuation: String): Boolean {
        val c1 = clause1.trim()
        if (c1.isEmpty()) return false
        val trimmed = rawContinuation.trimStart()
        if (trimmed.isEmpty()) return true
        if (trimmed.length < c1.length && c1.startsWith(trimmed, ignoreCase = true)) {
            return true
        }
        if (c1.length >= MIN_TAIL_OVERLAP_CHARS && trimmed.length < c1.length) {
            val c1Lower = c1.lowercase()
            val trimmedLower = trimmed.lowercase()
            val maxStart = c1Lower.length - MIN_TAIL_OVERLAP_CHARS
            for (start in 1..maxStart) {
                val sufLen = c1Lower.length - start
                if (trimmedLower.length < sufLen && c1Lower.regionMatches(start, trimmedLower, 0, trimmedLower.length)) {
                    return true
                }
            }
        }
        return false
    }

    /**
     * Strips any accidental prefix echo if a downstream server ignores `continue_final_message=true`
     * and repeats part or all of Clause 1. Returns (deduplicatedContinuation, strippedCharCount).
     */
    fun deduplicateContinuationPrefix(clause1: String, continuation: String): Pair<String, Int> {
        val c1 = clause1.trim()
        val cont = continuation
        if (c1.isEmpty() || cont.isEmpty()) return cont to 0

        val contTrimLead = cont.trimStart()
        val leadSpaces = cont.length - contTrimLead.length
        // 1. Exact full Clause-1 echo
        if (contTrimLead.startsWith(c1, ignoreCase = true)) {
            val rest = contTrimLead.substring(c1.length)
            return rest to (leadSpaces + c1.length)
        }
        // 2. Partial Clause-1 echo at end-of-stream (still a strict prefix of c1)
        if (contTrimLead.isNotEmpty() && c1.startsWith(contTrimLead, ignoreCase = true)) {
            return "" to cont.length
        }
        // 3. Suffix-of-Clause-1 == Prefix-of-Continuation overlap (>= 12 chars)
        val c1Lower = c1.lowercase()
        val contLower = contTrimLead.lowercase()
        val maxOverlap = minOf(c1Lower.length, contLower.length)
        for (len in maxOverlap downTo 12) {
            if (c1Lower.endsWith(contLower.substring(0, len))) {
                return contTrimLead.substring(len) to (leadSpaces + len)
            }
        }
        return cont to 0
    }

    fun joinClause1AndContinuation(clause1: String, continuation: String): String {
        val c1 = clause1.trimEnd()
        if (c1.isEmpty()) return continuation
        if (continuation.isEmpty()) return c1
        val firstCh = continuation[0]
        val needsSpace = !firstCh.isWhitespace() &&
            firstCh != ',' && firstCh != '.' && firstCh != ';' && firstCh != ':' &&
            firstCh != '!' && firstCh != '?' && firstCh != ')' && firstCh != ']'
        return if (needsSpace) "$c1 $continuation" else "$c1$continuation"
    }

    /**
     * Executes one full hybrid turn with strict atomic deadline arbitration, immediate probe
     * HTTP I/O cancellation on race loss, gated Clause-1 handoff, and split-delta echo dedup.
     *
     * [runBrainStream] receives `(assistantPrefix, cancelFlag, registerAbortHook, onDelta)`.
     * Implementations MUST pass a socket/connection disconnect callback to `registerAbortHook`
     * so blocked HTTP I/O aborts immediately on race loss.
     */
    fun executeHybridTurn(
        raceWindowMs: Long = DEFAULT_LAN_RACE_WINDOW_MS,
        prewarmed: Boolean = false,
        shouldCancel: () -> Boolean = { false },
        runBrainStream: (
            assistantPrefix: String,
            cancelStream: () -> Boolean,
            registerAbortHook: (() -> Unit) -> Unit,
            onDelta: (reasoningDelta: String, contentDelta: String, liveTokS: Double) -> Unit,
        ) -> HomeBrainStreamResult,
        runClause1FastTalker: (
            cancelClause1: () -> Boolean,
            onClause1Delta: (delta: String, liveTokS: Double) -> Unit,
        ) -> HybridClause1Result,
        onUiUpdate: (
            visibleText: String,
            reasoningText: String,
            liveTokS: Double,
            activeBadge: String,
            statusLine: String,
        ) -> Unit,
        onContinuationReasoningDelta: (String) -> Unit = {},
        onContinuationAnswerStarted: () -> Unit = {},
    ): HybridTurnResult {
        val t0Ns = System.nanoTime()
        val deadlineNs = t0Ns + raceWindowMs.coerceAtLeast(1L) * 1_000_000L
        fun elapsedMs(): Double = (System.nanoTime() - t0Ns) / 1_000_000.0

        val winner = AtomicReference(RaceWinner.UNDECIDED)
        val probeCancel = AtomicBoolean(false)
        val probeAbortHook = AtomicReference<(() -> Unit)?>(null)
        val probeFirstContentMs = AtomicReference(0.0)
        val probeLatch = CountDownLatch(1)
        val probeFinishedLatch = CountDownLatch(1)
        val probeResultRef = AtomicReference<HomeBrainStreamResult?>(null)

        val probeContentBuf = StringBuilder()
        val probeReasonBuf = StringBuilder()
        val probeLock = Any()

        fun abortProbeImmediately() {
            probeCancel.set(true)
            probeAbortHook.getAndSet(null)?.let { hook -> runCatching { hook() } }
        }

        // 1. Launch Home Brain T=0 race stream on a dedicated daemon thread
        val probeThread = Thread({
            val res = runCatching {
                runBrainStream(
                    "",
                    { shouldCancel() || probeCancel.get() },
                    { hook ->
                        probeAbortHook.set(hook)
                        // If probe was already canceled before hook registered, fire immediately!
                        if (probeCancel.get() || shouldCancel()) {
                            probeAbortHook.getAndSet(null)?.let { h -> runCatching { h() } }
                        }
                    },
                ) { rDelta, cDelta, liveTokS ->
                    val hasVisibleContent = cDelta.any { !it.isWhitespace() }
                    var canPublish = false
                    var snapText = ""
                    var snapReason = ""
                    synchronized(probeLock) {
                        if (rDelta.isNotEmpty()) probeReasonBuf.append(rDelta)
                        if (cDelta.isNotEmpty()) probeContentBuf.append(cDelta)

                        if (winner.get() == RaceWinner.UNDECIDED && hasVisibleContent) {
                            val nowNs = System.nanoTime()
                            if (nowNs <= deadlineNs && !shouldCancel() &&
                                winner.compareAndSet(RaceWinner.UNDECIDED, RaceWinner.FAST_PATH)
                            ) {
                                probeFirstContentMs.set((nowNs - t0Ns) / 1_000_000.0)
                                probeLatch.countDown()
                            } else {
                                // Deadline already passed; lose race cleanly and abort
                                winner.compareAndSet(RaceWinner.UNDECIDED, RaceWinner.BRIDGE_PATH)
                                probeLatch.countDown()
                                abortProbeImmediately()
                            }
                        }
                        if (winner.get() == RaceWinner.FAST_PATH && hasVisibleContent) {
                            canPublish = true
                            snapText = probeContentBuf.toString()
                            snapReason = probeReasonBuf.toString()
                        }
                    }
                    if (canPublish) {
                        onUiUpdate(
                            snapText,
                            snapReason,
                            liveTokS,
                            "Home LAN",
                            "Home Brain · Direct (${"%.0f".format(probeFirstContentMs.get())} ms TTFT)",
                        )
                    }
                }
            }.getOrElse { ex ->
                HomeBrainStreamResult(ok = false, error = ex.message ?: "Home Brain probe failed", finishReason = "error")
            }
            probeResultRef.set(res)
            probeLatch.countDown()
            probeFinishedLatch.countDown()
        }, "atlas-hybrid-probe").apply { isDaemon = true }
        probeThread.start()

        // 2. Wait strictly until absolute monotonic deadline (or early probe win/failure)
        val waitNs = (deadlineNs - System.nanoTime()).coerceAtLeast(0L)
        if (waitNs > 0L) {
            probeLatch.await(waitNs, TimeUnit.NANOSECONDS)
        }

        // Arbitrate winner atomically at deadline
        val finalWinner = if (winner.compareAndSet(RaceWinner.UNDECIDED, RaceWinner.BRIDGE_PATH)) {
            RaceWinner.BRIDGE_PATH
        } else {
            winner.get()
        }

        // ---- FAST PATH: Home Brain won atomically before deadline with visible non-blank content ----
        if (finalWinner == RaceWinner.FAST_PATH && !shouldCancel()) {
            probeFinishedLatch.await()
            val pRes = probeResultRef.get() ?: HomeBrainStreamResult(ok = false, error = "Missing probe result")
            val finalContent = synchronized(probeLock) { probeContentBuf.toString() }.ifEmpty { pRes.content }
            val finalReason = synchronized(probeLock) { probeReasonBuf.toString() }.ifEmpty { pRes.reasoning }
            val hasVisible = finalContent.any { !it.isWhitespace() }
            val tel = HybridTurnTelemetry(
                path = HybridTurnPath.FAST_PATH_DIRECT,
                raceWindowMs = raceWindowMs,
                prewarmed = prewarmed,
                brainProbeFirstContentMs = probeFirstContentMs.get(),
                brainCompletionTokens = pRes.completionTokens,
                brainTokPerSec = pRes.achievedTokPerSec,
                cachedPromptTokens = pRes.cachedPromptTokens,
                modelId = pRes.modelId,
            )
            return HybridTurnResult(
                ok = pRes.ok && hasVisible,
                fullContent = finalContent,
                reasoning = finalReason,
                continuationText = finalContent,
                telemetry = tel,
                finishReason = pRes.finishReason.ifBlank { "stop" },
                error = if (!hasVisible && pRes.error.isBlank()) "Empty Home Brain response" else pRes.error,
            )
        }

        // ---- BRIDGE PATH WON: IMMEDIATELY ABORT BLOCKED PROBE HTTP I/O ----
        abortProbeImmediately()

        // If probe already failed cleanly inside the race window (e.g., connection refused), report failure immediately
        if (probeFinishedLatch.count == 0L) {
            val earlyRes = probeResultRef.get()
            if (earlyRes != null && !earlyRes.ok && earlyRes.finishReason != "canceled") {
                return HybridTurnResult(
                    ok = false,
                    telemetry = HybridTurnTelemetry(
                        path = HybridTurnPath.FALLBACK_LOCAL,
                        raceWindowMs = raceWindowMs,
                        prewarmed = prewarmed,
                    ),
                    finishReason = "error",
                    error = earlyRes.error,
                )
            }
        }

        // 3. Run local Fast 0.8B for strictly Clause 1
        val clause1StartMs = elapsedMs()
        val rawClause1Buf = StringBuilder()
        val clause1Stop = AtomicBoolean(false)
        val clause1Res = runClause1FastTalker(
            { shouldCancel() || clause1Stop.get() },
        ) { delta, liveTokS ->
            if (delta.isNotEmpty()) {
                rawClause1Buf.append(delta)
                val liveClean = sanitizeZeroFiller(rawClause1Buf.toString())
                if (liveClean.any { !it.isWhitespace() } && !containsBannedFiller(liveClean)) {
                    onUiUpdate(liveClean, "", liveTokS, "Fast 0.8B", "Atlas Hybrid · Live opening")
                    val words = countWords(liveClean)
                    val trimmed = liveClean.trimEnd()
                    if ((words >= 8 && (trimmed.endsWith('.') || trimmed.endsWith('!') || trimmed.endsWith('?'))) ||
                        words >= CLAUSE1_MAX_WORDS
                    ) {
                        clause1Stop.set(true)
                    }
                }
            }
        }
        val clause1DoneMs = elapsedMs()
        val rawC1 = rawClause1Buf.toString().ifBlank { clause1Res.text }
        val clause1Finish = clause1Res.finishReason.ifBlank { if (clause1Res.ok) "stop" else "error" }
        val clause1Text = if (clause1Res.ok) sliceCleanClause1(rawC1, maxWords = CLAUSE1_MAX_WORDS) else ""
        val fillerFound = containsBannedFiller(clause1Text)
        val completeOpening = hasCompleteOpeningBoundary(clause1Text)
        val validClause1 = clause1Res.ok && completeOpening && !fillerFound
        val effectivePrefix = if (validClause1) clause1Text else ""
        val clause1Words = if (validClause1) countWords(clause1Text) else 0
        val modeledRunwayMs = if (validClause1) estimateModeledTtsRunwayMs(clause1Text) else 0L

        if (shouldCancel()) {
            return HybridTurnResult(
                ok = true,
                fullContent = effectivePrefix,
                clause1Text = effectivePrefix,
                telemetry = HybridTurnTelemetry(
                    path = if (validClause1) HybridTurnPath.BRIDGE_CLAUSE1_PREFIX_LOCKED else HybridTurnPath.FALLBACK_LOCAL,
                    raceWindowMs = raceWindowMs,
                    prewarmed = prewarmed,
                    clause1StartMs = clause1StartMs,
                    clause1DoneMs = clause1DoneMs,
                    clause1Tokens = clause1Res.generatedTokens,
                    clause1Words = clause1Words,
                    clause1FinishReason = clause1Finish,
                    modeledTtsRunwayMs = modeledRunwayMs,
                    fillerDetected = fillerFound,
                ),
                finishReason = "canceled",
            )
        }

        if (validClause1) {
            onUiUpdate(clause1Text, "", clause1Res.decodeTokPerSec, "Hybrid", "Atlas Hybrid · Continuing seamlessly...")
        } else {
            onUiUpdate("", "", 0.0, "Home LAN", "Home Brain · Continuing direct...")
        }

        // 4. Dispatch continuation (prefix-locked ONLY when validClause1 == true; else clean direct fallback)
        val tContStartNs = System.nanoTime()
        var firstContContentNs = 0L
        val rawContBuf = StringBuilder()
        val contReasonBuf = StringBuilder()
        val contAbortHook = AtomicReference<(() -> Unit)?>(null)
        var overlapStripped = 0

        val contRes = runBrainStream(
            effectivePrefix,
            shouldCancel,
            { hook -> contAbortHook.set(hook) },
        ) { rDelta, cDelta, liveTokS ->
            if (rDelta.isNotEmpty()) {
                contReasonBuf.append(rDelta)
                onContinuationReasoningDelta(rDelta)
                if (firstContContentNs == 0L) {
                    onUiUpdate(
                        if (validClause1) clause1Text else "",
                        contReasonBuf.toString(),
                        liveTokS,
                        "Home LAN",
                        if (validClause1) "Atlas Hybrid · Home Brain thinking..." else "Home Brain · Thinking...",
                    )
                }
            }
            if (cDelta.isNotEmpty()) {
                rawContBuf.append(cDelta)
                val rawStr = rawContBuf.toString()
                // Hold publishing while an echo split across small deltas is still a strict prefix of Clause 1
                if (validClause1 && isPendingSplitPrefixEcho(clause1Text, rawStr)) {
                    return@runBrainStream
                }
                val (deduped, stripped) = if (validClause1) {
                    deduplicateContinuationPrefix(clause1Text, rawStr)
                } else {
                    rawStr to 0
                }
                overlapStripped = stripped
                if (deduped.any { !it.isWhitespace() }) {
                    if (firstContContentNs == 0L) {
                        firstContContentNs = System.nanoTime()
                        onContinuationAnswerStarted()
                    }
                    val merged = if (validClause1) joinClause1AndContinuation(clause1Text, deduped) else deduped
                    onUiUpdate(
                        merged,
                        contReasonBuf.toString(),
                        liveTokS,
                        "Home LAN",
                        if (validClause1) "Atlas Hybrid · Seamless (${"%.0f".format(liveTokS)} tok/s)" else "Home Brain · Direct (${"%.0f".format(liveTokS)} tok/s)",
                    )
                }
            }
        }

        val finalRawCont = rawContBuf.toString().ifEmpty { contRes.content }
        val (finalCont, finalStripped) = if (validClause1) {
            deduplicateContinuationPrefix(clause1Text, finalRawCont)
        } else {
            finalRawCont to 0
        }
        if (finalStripped > overlapStripped) overlapStripped = finalStripped

        val hasVisibleContinuation = finalCont.any { !it.isWhitespace() }
        val handoffOk = contRes.ok && hasVisibleContinuation
        val mergedFinal = if (validClause1) joinClause1AndContinuation(clause1Text, finalCont) else finalCont
        val contTtftMs = if (firstContContentNs > 0L) {
            (firstContContentNs - tContStartNs) / 1_000_000.0
        } else {
            contRes.firstTokenTtftMs
        }
        val modeledMarginMs = if (validClause1 && handoffOk) modeledRunwayMs - contTtftMs.roundToLong() else 0L

        val resultPath = when {
            !handoffOk -> HybridTurnPath.FALLBACK_LOCAL
            validClause1 -> HybridTurnPath.BRIDGE_CLAUSE1_PREFIX_LOCKED
            else -> HybridTurnPath.FALLBACK_DIRECT_NO_CLAUSE1
        }
        val resultErr = when {
            !contRes.ok -> contRes.error
            !hasVisibleContinuation -> "Home Brain returned no visible continuation content"
            else -> ""
        }

        val tel = HybridTurnTelemetry(
            path = resultPath,
            raceWindowMs = raceWindowMs,
            prewarmed = prewarmed,
            clause1StartMs = clause1StartMs,
            clause1DoneMs = clause1DoneMs,
            clause1Tokens = clause1Res.generatedTokens,
            clause1Words = clause1Words,
            clause1FinishReason = clause1Finish,
            modeledTtsRunwayMs = modeledRunwayMs,
            continuationRequestTtftMs = contTtftMs,
            modeledRunwayMarginMs = modeledMarginMs,
            fillerDetected = fillerFound,
            overlapStrippedChars = overlapStripped,
            brainCompletionTokens = contRes.completionTokens,
            brainTokPerSec = contRes.achievedTokPerSec,
            cachedPromptTokens = contRes.cachedPromptTokens,
            modelId = contRes.modelId,
        )

        return HybridTurnResult(
            ok = handoffOk,
            fullContent = if (handoffOk) mergedFinal else effectivePrefix,
            reasoning = contReasonBuf.toString().ifEmpty { contRes.reasoning },
            clause1Text = effectivePrefix,
            continuationText = if (handoffOk) finalCont else "",
            telemetry = tel,
            finishReason = if (handoffOk) contRes.finishReason.ifBlank { "stop" } else "error",
            error = resultErr,
        )
    }
}
