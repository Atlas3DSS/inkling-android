package com.atlas3d.inkling.mobile.runtime

import android.content.ContentValues
import android.database.sqlite.SQLiteDatabase
import java.io.File

/**
 * Writer authority for the shared Verified Ledger.
 *
 * Strict invariant: [FAST_08B] is READ-ONLY and may never commit facts.
 * Only deterministic host verifiers ([HOST_VERIFIER]) or verified Big Brain passes
 * ([BIG_BRAIN_VERIFIED]) may write, subject to monotonic keep-best checks.
 */
enum class LedgerWriterRole {
    FAST_08B,
    HOST_VERIFIER,
    BIG_BRAIN_VERIFIED,
}

data class VerifiedLedgerFact(
    val domain: String,
    val factKey: String,
    val factText: String,
    val confidence: Double,
    val verifierTag: String,
    val sourceModel: String,
    val updatedAtMs: Long = System.currentTimeMillis(),
)

data class LedgerCommitResult(
    val committed: Boolean,
    val reason: String,
)

data class LedgerRetrievalResult(
    val domain: String,
    val facts: List<VerifiedLedgerFact>,
    val totalBytes: Int,
    val lookupMs: Double,
    val formattedBlock: String,
)

interface VerifiedLedgerBackend {
    fun getFact(domain: String, factKey: String): VerifiedLedgerFact?
    fun putFact(fact: VerifiedLedgerFact)
    fun queryDomain(domain: String, limit: Int): List<VerifiedLedgerFact>
    fun close() {}
}

/**
 * Pure-Kotlin in-memory backend with identical semantics to [AndroidSqliteVerifiedLedgerBackend]
 * for deterministic JVM unit tests without Android framework mocks.
 */
class InMemoryVerifiedLedgerBackend : VerifiedLedgerBackend {
    private val map = LinkedHashMap<Pair<String, String>, VerifiedLedgerFact>()

    @Synchronized
    override fun getFact(domain: String, factKey: String): VerifiedLedgerFact? =
        map[domain to factKey]

    @Synchronized
    override fun putFact(fact: VerifiedLedgerFact) {
        map[fact.domain to fact.factKey] = fact
    }

    @Synchronized
    override fun queryDomain(domain: String, limit: Int): List<VerifiedLedgerFact> =
        map.values
            .asSequence()
            .filter { it.domain == domain }
            .sortedWith(compareByDescending<VerifiedLedgerFact> { it.confidence }.thenByDescending { it.updatedAtMs })
            .take(limit)
            .toList()
}

/**
 * Shared model-agnostic SQLite Verified Ledger backend (WAL mode, indexed domain lookup <2ms).
 * Readable identically by Qwen3.5-0.8B, Inkling-2-Mini, and desktop Qwen3.8-27B/177B tools.
 */
class AndroidSqliteVerifiedLedgerBackend(
    private val dbFile: File,
) : VerifiedLedgerBackend {

    private var db: SQLiteDatabase? = null

    @Synchronized
    private fun ensureOpen(): SQLiteDatabase {
        db?.let { if (it.isOpen) return it }
        dbFile.parentFile?.let { if (!it.exists()) it.mkdirs() }
        val opened = SQLiteDatabase.openOrCreateDatabase(dbFile, null)
        runCatching { opened.enableWriteAheadLogging() }
        opened.execSQL(
            """
            CREATE TABLE IF NOT EXISTS verified_facts (
                domain TEXT NOT NULL,
                fact_key TEXT NOT NULL,
                fact_text TEXT NOT NULL,
                confidence REAL NOT NULL,
                verifier_tag TEXT NOT NULL,
                source_model TEXT NOT NULL,
                updated_at_ms INTEGER NOT NULL,
                PRIMARY KEY (domain, fact_key)
            )
            """.trimIndent(),
        )
        opened.execSQL(
            """
            CREATE INDEX IF NOT EXISTS idx_verified_facts_domain
                ON verified_facts(domain, confidence DESC, updated_at_ms DESC)
            """.trimIndent(),
        )
        db = opened
        return opened
    }

    @Synchronized
    override fun getFact(domain: String, factKey: String): VerifiedLedgerFact? {
        val database = ensureOpen()
        database.rawQuery(
            "SELECT domain, fact_key, fact_text, confidence, verifier_tag, source_model, updated_at_ms " +
                "FROM verified_facts WHERE domain = ? AND fact_key = ? LIMIT 1",
            arrayOf(domain, factKey),
        ).use { c ->
            if (!c.moveToFirst()) return null
            return VerifiedLedgerFact(
                domain = c.getString(0),
                factKey = c.getString(1),
                factText = c.getString(2),
                confidence = c.getDouble(3),
                verifierTag = c.getString(4),
                sourceModel = c.getString(5),
                updatedAtMs = c.getLong(6),
            )
        }
    }

    @Synchronized
    override fun putFact(fact: VerifiedLedgerFact) {
        val database = ensureOpen()
        val cv = ContentValues().apply {
            put("domain", fact.domain)
            put("fact_key", fact.factKey)
            put("fact_text", fact.factText)
            put("confidence", fact.confidence)
            put("verifier_tag", fact.verifierTag)
            put("source_model", fact.sourceModel)
            put("updated_at_ms", fact.updatedAtMs)
        }
        database.insertWithOnConflict("verified_facts", null, cv, SQLiteDatabase.CONFLICT_REPLACE)
    }

    @Synchronized
    override fun queryDomain(domain: String, limit: Int): List<VerifiedLedgerFact> {
        val database = ensureOpen()
        val out = ArrayList<VerifiedLedgerFact>(limit.coerceAtMost(64))
        database.rawQuery(
            "SELECT domain, fact_key, fact_text, confidence, verifier_tag, source_model, updated_at_ms " +
                "FROM verified_facts WHERE domain = ? ORDER BY confidence DESC, updated_at_ms DESC LIMIT ?",
            arrayOf(domain, limit.toString()),
        ).use { c ->
            while (c.moveToNext()) {
                out.add(
                    VerifiedLedgerFact(
                        domain = c.getString(0),
                        factKey = c.getString(1),
                        factText = c.getString(2),
                        confidence = c.getDouble(3),
                        verifierTag = c.getString(4),
                        sourceModel = c.getString(5),
                        updatedAtMs = c.getLong(6),
                    )
                )
            }
        }
        return out
    }

    @Synchronized
    override fun close() {
        runCatching { db?.close() }
        db = null
    }
}

/**
 * Shared Read-Only Verified Ledger coordinator enforcing:
 *   1. Strict 0.8B read-only policy (only host verifiers & verified Big Brain passes may commit).
 *   2. Monotonic keep-best updates (never overwrite a verified fact with lower-confidence or degraded text).
 *   3. Strictly domain-scoped top 2-4 compact fact retrieval (<1-4 KB, zero cross-domain dump)
 *      shared verbatim between the Big Brain and the 0.8B 4th-Wall Co-Pilot.
 */
class VerifiedLedgerStore(
    private val backend: VerifiedLedgerBackend,
) {
    companion object {
        const val MAX_FACTS_HARD_CAP = 4
        const val DEFAULT_MAX_BYTES = 2048
        const val HARD_MAX_BYTES = 4096
        const val MAX_SINGLE_FACT_BYTES = 768
        private const val CANDIDATE_SCAN_LIMIT = 48

        private val stopWords = setOf(
            "the", "and", "for", "with", "that", "this", "from", "what", "when", "where",
            "which", "about", "into", "your", "have", "does", "will", "would", "could",
            "should", "please", "explain", "show", "give", "make", "how", "why", "are", "was",
        )

        private val domainRules: List<Pair<String, Set<String>>> = listOf(
            "physics" to setOf(
                "maxwell", "einstein", "relativity", "quantum", "schrodinger", "dirac",
                "lagrangian", "hamiltonian", "entropy", "thermodynamics", "electromagnetic",
                "gravity", "spacetime", "photon", "momentum", "tensor", "field", "physics",
            ),
            "math" to setOf(
                "prime", "primes", "euclid", "proof", "theorem", "lemma", "integral", "derivative",
                "matrix", "eigenvalue", "irrational", "sqrt", "polynomial", "algebra", "topology",
                "calculus", "equation", "probability", "riemann", "fibonacci", "gcd", "modulo",
            ),
            "chemistry" to setOf(
                "molecule", "molecular", "reaction", "catalyst", "enthalpy", "stoichiometry",
                "molar", "orbital", "isotope", "covalent", "ionic", "polymer", "acid", "alkali",
                "chemistry", "chemical", "valence", "reagent", "solvent", "synthesis",
            ),
            "code" to setOf(
                "kotlin", "python", "rust", "cpp", "vulkan", "shader", "glsl", "cuda", "sqlite",
                "compiler", "algorithm", "thread", "mutex", "async", "coroutine", "gradle",
                "cmake", "docker", "linux", "kernel", "api", "http", "json", "regex", "bug",
            ),
            "hardware" to setOf(
                "adreno", "snapdragon", "rtx", "pro6000", "blackwell", "v100", "gpu", "npu",
                "vram", "lpddr5", "ufs", "bandwidth", "exl3", "fp8", "q4", "kv", "voltron",
                "s24", "s26", "tablet", "battery", "thermal", "tok",
            ),
        )

        fun normalizeDomain(raw: String): String =
            raw.trim().lowercase().replace(Regex("[^a-z0-9_\\-]"), "").ifBlank { "general" }

        fun tokenize(text: String): Set<String> =
            Regex("[a-z0-9_]+")
                .findAll(text.lowercase())
                .map { it.value }
                .filter { it.length >= 3 && it !in stopWords }
                .toSet()

        fun classifyDomain(prompt: String): String {
            val tokens = tokenize(prompt)
            if (tokens.isEmpty()) return "general"
            var bestDomain = "general"
            var bestScore = 0
            for ((domain, keywords) in domainRules) {
                val hits = tokens.count { it in keywords }
                if (hits > bestScore) {
                    bestScore = hits
                    bestDomain = domain
                }
            }
            return bestDomain
        }
    }

    /**
     * Commits a verified fact under strict authority + monotonic keep-best invariants.
     */
    fun commitVerifiedFact(
        fact: VerifiedLedgerFact,
        writerRole: LedgerWriterRole,
    ): LedgerCommitResult {
        if (writerRole == LedgerWriterRole.FAST_08B) {
            return LedgerCommitResult(committed = false, reason = "rejected_read_only_08b")
        }
        val cleanDomain = normalizeDomain(fact.domain)
        val cleanKey = fact.factKey.trim().take(96)
        val cleanText = fact.factText.trim().replace(Regex("\\s+"), " ")
        val cleanVerifier = fact.verifierTag.trim().take(64)
        if (cleanKey.isEmpty() || cleanText.isEmpty() || cleanVerifier.isEmpty()) {
            return LedgerCommitResult(committed = false, reason = "rejected_empty_fields")
        }
        if (fact.confidence.isNaN() || fact.confidence < 0.0 || fact.confidence > 1.0) {
            return LedgerCommitResult(committed = false, reason = "rejected_invalid_confidence")
        }
        val textBytes = cleanText.toByteArray(Charsets.UTF_8).size
        if (textBytes > MAX_SINGLE_FACT_BYTES) {
            return LedgerCommitResult(committed = false, reason = "rejected_fact_too_large")
        }

        val normalized = fact.copy(
            domain = cleanDomain,
            factKey = cleanKey,
            factText = cleanText,
            verifierTag = cleanVerifier,
            sourceModel = fact.sourceModel.trim().ifBlank { "host_verifier" }.take(64),
        )

        val existing = backend.getFact(cleanDomain, cleanKey)
        if (existing != null) {
            // Monotonic keep-best: never regress confidence, and on equal confidence never replace
            // a verified fact with a severely truncated fragment.
            if (normalized.confidence < existing.confidence) {
                return LedgerCommitResult(committed = false, reason = "rejected_lower_confidence")
            }
            if (normalized.confidence == existing.confidence &&
                normalized.factText.length < (existing.factText.length / 2).coerceAtLeast(16)
            ) {
                return LedgerCommitResult(committed = false, reason = "rejected_degraded_retry")
            }
        }

        backend.putFact(normalized)
        return LedgerCommitResult(committed = true, reason = if (existing == null) "inserted" else "updated_monotonic")
    }

    /**
     * Strictly domain-scoped read-only retrieval (top 2-4 compact facts, <= 4 KB, zero cross-domain dump).
     */
    fun retrieveScopedFacts(
        prompt: String,
        domainOverride: String? = null,
        maxFacts: Int = MAX_FACTS_HARD_CAP,
        maxBytes: Int = DEFAULT_MAX_BYTES,
    ): LedgerRetrievalResult {
        val t0Ns = System.nanoTime()
        val domain = domainOverride?.let(::normalizeDomain) ?: classifyDomain(prompt)
        val clampedFacts = maxFacts.coerceIn(1, MAX_FACTS_HARD_CAP)
        val clampedBytes = maxBytes.coerceIn(256, HARD_MAX_BYTES)
        val promptTokens = tokenize(prompt)

        val candidates = backend.queryDomain(domain, CANDIDATE_SCAN_LIMIT)
        if (candidates.isEmpty()) {
            val ms = (System.nanoTime() - t0Ns) / 1_000_000.0
            return LedgerRetrievalResult(
                domain = domain,
                facts = emptyList(),
                totalBytes = 0,
                lookupMs = ms,
                formattedBlock = "",
            )
        }

        val ranked = candidates.sortedWith(
            compareByDescending<VerifiedLedgerFact> { f ->
                val factTokens = tokenize("${f.factKey} ${f.factText}")
                val overlap = if (promptTokens.isEmpty()) 0 else promptTokens.count { it in factTokens }
                overlap * 2.0 + f.confidence
            }.thenByDescending { it.confidence }.thenByDescending { it.updatedAtMs },
        )

        val header = "Verified Ledger [$domain]:"
        val sb = StringBuilder(header)
        var usedBytes = header.toByteArray(Charsets.UTF_8).size
        val selected = ArrayList<VerifiedLedgerFact>(clampedFacts)

        for (fact in ranked) {
            if (selected.size >= clampedFacts) break
            val line = "\n- [${fact.factKey}] ${fact.factText}"
            val lineBytes = line.toByteArray(Charsets.UTF_8).size
            if (usedBytes + lineBytes > clampedBytes) continue
            sb.append(line)
            usedBytes += lineBytes
            selected.add(fact)
        }

        val ms = (System.nanoTime() - t0Ns) / 1_000_000.0
        val block = if (selected.isEmpty()) "" else sb.toString()
        return LedgerRetrievalResult(
            domain = domain,
            facts = selected,
            totalBytes = if (selected.isEmpty()) 0 else usedBytes,
            lookupMs = ms,
            formattedBlock = block,
        )
    }

    fun close() = backend.close()
}
