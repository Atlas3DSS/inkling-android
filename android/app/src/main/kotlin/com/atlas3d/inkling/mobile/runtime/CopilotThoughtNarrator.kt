package com.atlas3d.inkling.mobile.runtime

import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/**
 * Asynchronous 4th-Wall Co-Pilot Thought Narrator.
 *
 * Watches a remote Big Brain (Voltron peer phone OR Home Desktop GPU) stream reasoning tokens via
 * a non-blocking ring buffer (ZERO wait/tax on the Big Brain). Once thinking exceeds [minThinkingDelayMs]
 * (~1.5s) and accumulates a ~40-60 token beat, the idle local 0.8B Fast Talker emits a cheeky,
 * strictly grounded 4th-wall aside referencing ONLY already-emitted thinking tokens (and optional
 * shared Verified Ledger facts).
 *
 * The exact millisecond `</think>` closes and answer token 1 arrives ([onAnswerTokenStarted]),
 * narration halts immediately and cancels any in-flight 0.8B decode for clean cutover.
 */
class CopilotThoughtNarrator(
    private val brainLabel: String,
    private val userPrompt: String,
    private val verifiedLedgerBlock: String = "",
    private val minThinkingDelayMs: Long = DEFAULT_MIN_THINKING_DELAY_MS,
    private val minBeatChars: Int = DEFAULT_MIN_BEAT_CHARS,
    private val maxBeatChars: Int = DEFAULT_MAX_BEAT_CHARS,
    private val maxBeats: Int = DEFAULT_MAX_BEATS,
    private val clockMs: () -> Long = System::currentTimeMillis,
    private val shouldCancelTurn: () -> Boolean = { false },
    private val onCancelFastTalker: () -> Unit = {},
    private val runFastNarratorBeat: (
        messages: List<ChatWireMessage>,
        shouldCancelBeat: () -> Boolean,
        onLiveBeatText: (String) -> Unit,
    ) -> String,
    private val onNarrationUpdate: (String) -> Unit,
) {
    companion object {
        const val DEFAULT_MIN_THINKING_DELAY_MS = 1_500L
        const val DEFAULT_MIN_BEAT_CHARS = 160   // ~40 tokens
        const val DEFAULT_MAX_BEAT_CHARS = 260   // ~60 tokens
        const val DEFAULT_MAX_BEATS = 6
        private const val RING_MAX_CHARS = 16_384

        fun buildNarratorMessages(
            brainLabel: String,
            userPrompt: String,
            newThinkingSnippet: String,
            priorBeats: List<String>,
            verifiedLedgerBlock: String = "",
        ): List<ChatWireMessage> {
            val sys = buildString {
                append("You are the witty, warm 0.8B co-pilot sitting beside the user watching ")
                append(brainLabel)
                append(" think out loud in real time. ")
                append("Break the 4th wall with ONE short, cheeky aside (10 to 22 words, single sentence) ")
                append("reacting ONLY to what ")
                append(brainLabel)
                append(" literally just wrote in its current thought snippet—for example, grabbing an equation, ")
                append("double-checking a sign, splitting cases, backtracking, or checking verified facts. ")
                append("STRICT GROUNDING RULES: NEVER invent steps not in the snippet, NEVER guess or spoil the final answer, ")
                append("and NEVER contradict the Verified Ledger facts below.")
                if (verifiedLedgerBlock.isNotBlank()) {
                    append("\n\n").append(verifiedLedgerBlock.trim())
                }
            }
            val user = buildString {
                append("User asked: ").append(userPrompt.trim().take(240)).append("\n")
                if (priorBeats.isNotEmpty()) {
                    append("Your earlier asides (do not repeat): ")
                    append(priorBeats.takeLast(3).joinToString(" | ")).append("\n")
                }
                append(brainLabel).append("'s latest emitted thinking beat:\n\"")
                append(newThinkingSnippet.trim())
                append("\"\nWrite one grounded 4th-wall co-pilot aside now:")
            }
            return listOf(
                ChatWireMessage(role = "system", content = sys),
                ChatWireMessage(role = "user", content = user),
            )
        }

        fun cleanNarratorAside(raw: String): String {
            var s = raw
                .replace(Regex("<think>.*?</think>", setOf(RegexOption.DOT_MATCHES_ALL, RegexOption.IGNORE_CASE)), " ")
                .replace(Regex("\\s+"), " ")
                .trim()
                .trim('"', '\'', '“', '”')
            if (s.isEmpty()) return ""
            // Keep at most 1-2 tight sentences (<= 180 chars)
            if (s.length > 180) {
                val cut = s.lastIndexOf('.', 180).takeIf { it >= 40 }
                    ?: s.lastIndexOf(' ', 180).takeIf { it >= 40 }
                    ?: 180
                s = s.substring(0, cut).trim()
            }
            return s
        }
    }

    private val ringLock = Any()
    private val ringBuf = StringBuilder()
    private var readCursor = 0
    private val firstReasoningMs = AtomicLong(0L)
    private val answerStarted = AtomicBoolean(false)
    private val closed = AtomicBoolean(false)
    private val beatCount = AtomicInteger(0)
    private val completedBeats = mutableListOf<String>()
    @Volatile
    private var workerThread: Thread? = null

    /**
     * Non-blocking O(1) push from the Big Brain stream callback. Never waits on the 0.8B model.
     */
    fun onReasoningDelta(delta: String) {
        if (delta.isEmpty() || answerStarted.get() || closed.get()) return
        val now = clockMs()
        firstReasoningMs.compareAndSet(0L, now)
        synchronized(ringLock) {
            ringBuf.append(delta)
            if (ringBuf.length > RING_MAX_CHARS) {
                val drop = ringBuf.length - RING_MAX_CHARS
                ringBuf.delete(0, drop)
                readCursor = (readCursor - drop).coerceAtLeast(0)
            }
        }
    }

    /**
     * Instant cutover hook called the exact millisecond answer token 1 arrives (`</think>` closed).
     */
    fun onAnswerTokenStarted() {
        if (answerStarted.compareAndSet(false, true)) {
            runCatching { onCancelFastTalker() }
            // Repost only cleanly completed beats (drops any half-streamed partial line)
            val snap = snapshotCompletedBeats()
            if (snap.isNotEmpty()) {
                onNarrationUpdate(snap)
            }
        }
    }

    fun isCutOver(): Boolean = answerStarted.get()

    fun completedBeatCount(): Int = synchronized(completedBeats) { completedBeats.size }

    fun snapshotCompletedBeats(): String = synchronized(completedBeats) {
        completedBeats.joinToString("\n")
    }

    /**
     * Extracts the next ready ~40-60 token thinking beat if the >=1.5s gate and min char threshold
     * are satisfied. Pure non-blocking read suitable for direct unit testing.
     */
    fun pollNextReadyBeat(): String? {
        if (answerStarted.get() || closed.get() || shouldCancelTurn()) return null
        if (beatCount.get() >= maxBeats) return null
        val tFirst = firstReasoningMs.get()
        if (tFirst == 0L) return null
        if (clockMs() - tFirst < minThinkingDelayMs) return null

        synchronized(ringLock) {
            val available = ringBuf.length - readCursor
            if (available < minBeatChars) return null
            val windowEnd = (readCursor + maxBeatChars).coerceAtMost(ringBuf.length)
            val slice = ringBuf.substring(readCursor, windowEnd)
            val cut = findCleanBeatBoundary(slice, minBeatChars)
            val beat = slice.substring(0, cut).trim()
            readCursor += cut
            return beat.takeIf { it.length >= 24 }
        }
    }

    private fun findCleanBeatBoundary(slice: String, minChars: Int): Int {
        if (slice.length <= minChars) return slice.length
        for (i in slice.length - 1 downTo minChars) {
            val ch = slice[i]
            if (ch == '\n' || ch == '.' || ch == '?' || ch == '!') {
                return i + 1
            }
        }
        for (i in slice.length - 1 downTo minChars) {
            if (slice[i].isWhitespace()) return i + 1
        }
        return slice.length
    }

    fun startAsync() {
        if (workerThread != null || closed.get() || answerStarted.get()) return
        val t = Thread({
            while (!closed.get() && !answerStarted.get() && !shouldCancelTurn() && beatCount.get() < maxBeats) {
                val beat = pollNextReadyBeat()
                if (beat == null) {
                    try {
                        Thread.sleep(80L)
                    } catch (_: InterruptedException) {
                        break
                    }
                    continue
                }
                val prior = synchronized(completedBeats) { completedBeats.toList() }
                val msgs = buildNarratorMessages(
                    brainLabel = brainLabel,
                    userPrompt = userPrompt,
                    newThinkingSnippet = beat,
                    priorBeats = prior,
                    verifiedLedgerBlock = verifiedLedgerBlock,
                )
                val rawAside = runCatching {
                    runFastNarratorBeat(
                        msgs,
                        { closed.get() || answerStarted.get() || shouldCancelTurn() },
                    ) { livePartial ->
                        if (!answerStarted.get() && !closed.get()) {
                            val cleanLive = cleanNarratorAside(livePartial)
                            if (cleanLive.length >= 12) {
                                val combined = buildString {
                                    if (prior.isNotEmpty()) {
                                        append(prior.joinToString("\n")).append('\n')
                                    }
                                    append("• ").append(cleanLive)
                                }
                                onNarrationUpdate(combined)
                            }
                        }
                    }
                }.getOrDefault("")

                if (answerStarted.get() || closed.get() || shouldCancelTurn()) break
                val cleaned = cleanNarratorAside(rawAside)
                if (cleaned.split(Regex("\\s+")).count { it.isNotEmpty() } >= 4) {
                    synchronized(completedBeats) {
                        completedBeats.add("• $cleaned")
                    }
                    beatCount.incrementAndGet()
                    onNarrationUpdate(snapshotCompletedBeats())
                }
            }
        }, "atlas-copilot-narrator").apply {
            isDaemon = true
            start()
        }
        workerThread = t
    }

    fun stopAndJoin(timeoutMs: Long = 350L) {
        closed.set(true)
        if (!answerStarted.get()) {
            runCatching { onCancelFastTalker() }
        }
        workerThread?.let { t ->
            t.interrupt()
            runCatching { t.join(timeoutMs) }
        }
        workerThread = null
    }
}
