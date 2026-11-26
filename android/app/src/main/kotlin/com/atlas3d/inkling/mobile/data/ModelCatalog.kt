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

data class PinnedFileSpec(
    val relativePath: String,
    val expectedBytes: Long,
    val expectedSha256Hex: String,
) {
    fun hasValidPin(): Boolean = expectedBytes > 0L && ModelSpec.isValidSha256Hex(expectedSha256Hex)
}

data class ModelManifestSpec(
    val id: String,
    val displayName: String,
    val quantSummary: String,
    val directoryName: String,
    val files: List<PinnedFileSpec>,
    val defaultBaseUrl: String,
) {
    val totalExpectedBytes: Long
        get() = files.sumOf { it.expectedBytes }

    fun hasPinnedFiles(): Boolean = files.isNotEmpty() && files.all { it.hasValidPin() }
}

object ModelCatalog {
    /**
     * Legacy single-file `.ingine` bundle slot (intentionally unpinned until single-file packaging ships).
     */
    val PrimaryModel = ModelSpec(
        id = "inkling-2-mini-exl3-9g",
        displayName = "Inkling-2-Mini (9.6 GB EXL3)",
        quantSummary = "EXL3 2/3-bit + FP8 E4M3 · Vulkan + KleidiAI · 4-Slot KV",
        fileName = "inkling-2-mini-exl3-9g.ingine",
        expectedBytes = 9_630_407_204L,
        expectedSha256Hex = "",
        defaultDownloadUrl = "",
    )

    /**
     * Pinned 7-file unpacked EXL3 checkpoint manifest (`Inkling-2-Mini-atlas-exl3-9g-fp8disk`).
     * Default remote base URL stays empty until public hosting (e.g. Hugging Face) is approved;
     * users can supply a local LAN, Atlas Companion Host, or mirror base URL at runtime.
     */
    val PrimaryExl3Manifest = ModelManifestSpec(
        id = "inkling-2-mini-atlas-exl3-9g-fp8disk",
        displayName = "Inkling-2-Mini (9.6 GB EXL3)",
        quantSummary = "EXL3 2/3-bit + FP8 E4M3 · Vulkan + KleidiAI · 4-Slot KV",
        directoryName = "Inkling-2-Mini-atlas-exl3-9g-fp8disk",
        defaultBaseUrl = "",
        files = listOf(
            PinnedFileSpec(
                relativePath = "config.json",
                expectedBytes = 2_699L,
                expectedSha256Hex = "8216dd43157f5474cfff88f486a1e433fef703c674f694e485a86a761c412b1e",
            ),
            PinnedFileSpec(
                relativePath = "hf_quant_config.json",
                expectedBytes = 67_902L,
                expectedSha256Hex = "2c643fa33b750ecad742580c23cd16db33050cf556f3be6f42175712e821c7f4",
            ),
            PinnedFileSpec(
                relativePath = "model.safetensors.index.json",
                expectedBytes = 120_577L,
                expectedSha256Hex = "0077a245241f51c01b57d265bfeedf338b1ddf39b9e450b060fdecaf0bf7cd23",
            ),
            PinnedFileSpec(
                relativePath = "chat_template.jinja",
                expectedBytes = 6_868L,
                expectedSha256Hex = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
            ),
            PinnedFileSpec(
                relativePath = "tokenizer.json",
                expectedBytes = 26_178_678L,
                expectedSha256Hex = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
            ),
            PinnedFileSpec(
                relativePath = "model-00001-of-00002.safetensors",
                expectedBytes = 8_967_467_000L,
                expectedSha256Hex = "f8dec86076f6c074e6b0b6285e8380edde1955d07f90d3cc746633aa8d3e4b94",
            ),
            PinnedFileSpec(
                relativePath = "model-00002-of-00002.safetensors",
                expectedBytes = 636_563_480L,
                expectedSha256Hex = "2d43e37dcc86ed0a3bcde1ec79d6d8bfd54ca3aab54defb50aafc1b80eee41c7",
            ),
        ),
    )
}
