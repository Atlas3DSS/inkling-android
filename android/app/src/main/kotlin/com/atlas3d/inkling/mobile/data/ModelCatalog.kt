package com.atlas3d.inkling.mobile.data

/**
 * Single curated on-device model shipped in Atlas Inkling (no multi-agent arrays on phone).
 */
enum class ThinkingMode(val label: String, val maxReasoningTokens: Int) {
    OFF("Off", 0),
    LOW("Low", 128),
    MEDIUM("Med", 384);

    companion object {
        fun fromName(name: String?): ThinkingMode =
            entries.firstOrNull { it.name.equals(name, ignoreCase = true) } ?: LOW
    }
}

data class ModelSpec(
    val id: String,
    val displayName: String,
    val quantSummary: String,
    val fileName: String,
    val expectedBytes: Long,
    val expectedSha256Hex: String,
    val defaultDownloadUrl: String,
) {
    fun hasPinnedArtifact(): Boolean = expectedBytes > 0L && isValidSha256Hex(expectedSha256Hex)

    companion object {
        fun isValidSha256Hex(value: String): Boolean =
            value.length == 64 && value.all { ch ->
                ch in '0'..'9' || ch in 'a'..'f' || ch in 'A'..'F'
            }
    }
}

object ModelCatalog {
    val PrimaryModel = ModelSpec(
        id = "inkling-2-mini-exl3-9g",
        displayName = "Inkling-2-Mini (9 GB)",
        quantSummary = "EXL3 2/3-bit + FP8 E4M3 · Native Vision · Vulkan + KleidiAI",
        fileName = "inkling-2-mini-exl3-9g.ingine",
        expectedBytes = 9_160_000_000L,
        expectedSha256Hex = "",
        defaultDownloadUrl = "",
    )
}
