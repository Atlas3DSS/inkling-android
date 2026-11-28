package com.atlas3d.inkling.mobile.data

import com.atlas3d.inkling.mobile.runtime.InklingNativeBridge
import com.atlas3d.inkling.mobile.runtime.MiniJson
import java.io.File
import java.security.MessageDigest

sealed class LocalCheckpointResult {
    data object NoneFound : LocalCheckpointResult()
    data class Verified(
        val modelDir: File,
        val totalWeightBytes: Long,
        val fingerprintSha256Hex: String,
        val exl3Layers: Int,
        val exl3TwoBitCount: Int,
        val exl3ThreeBitCount: Int,
    ) : LocalCheckpointResult()

    data class Rejected(val candidateDir: File, val reason: String) : LocalCheckpointResult()
}

/**
 * Discovers and validates unpacked local Inkling-2-Mini EXL3 safetensors checkpoint directories
 * (`config.json`, `hf_quant_config.json`, `model.safetensors.index.json`, `tokenizer.json`,
 * `chat_template.jinja`) plus native structural validation via `inspectModelDirJson`.
 * Never marks 1-byte files, partial directories, or unverified checkpoints as ready.
 */
class LocalCheckpointDetector(
    private val inspectNativeJson: (String) -> String = InklingNativeBridge::inspectModelDirJson,
) {
    fun scan(candidateRoots: List<File>): LocalCheckpointResult {
        val candidates = linkedSetOf<File>()
        for (root in candidateRoots) {
            if (!root.exists()) continue
            if (root.isDirectory) {
                if (looksLikeCheckpointCandidate(root)) {
                    candidates.add(root)
                }
                root.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name }?.forEach { sub ->
                    if (looksLikeCheckpointCandidate(sub)) {
                        candidates.add(sub)
                    }
                }
            }
        }

        var firstRejected: LocalCheckpointResult.Rejected? = null
        for (dir in candidates) {
            when (val res = inspectDir(dir)) {
                is LocalCheckpointResult.Verified -> return res
                is LocalCheckpointResult.Rejected -> {
                    if (firstRejected == null) firstRejected = res
                }
                LocalCheckpointResult.NoneFound -> Unit
            }
        }
        return firstRejected ?: LocalCheckpointResult.NoneFound
    }

    fun inspectDir(dir: File): LocalCheckpointResult {
        if (!dir.isDirectory) {
            return LocalCheckpointResult.Rejected(dir, "Checkpoint path is not a directory")
        }
        for (name in REQUIRED_FILES) {
            val f = File(dir, name)
            if (!f.isFile || f.length() < MIN_METADATA_FILE_BYTES) {
                return LocalCheckpointResult.Rejected(
                    dir,
                    "Missing or truncated required checkpoint file: $name",
                )
            }
        }

        val parsed = runCatching { MiniJson.parseObject(inspectNativeJson(dir.absolutePath)) }
            .getOrElse { ex ->
                return LocalCheckpointResult.Rejected(dir, "Failed to parse native inspection: ${ex.message}")
            }

        val valid = parsed["valid"] as? Boolean ?: false
        val totalBytes = (parsed["total_weight_bytes"] as? Number)?.toLong() ?: 0L
        val exl3Layers = (parsed["exl3_layers"] as? Number)?.toInt() ?: 0
        val exl3_2 = (parsed["exl3_2_count"] as? Number)?.toInt() ?: 0
        val exl3_3 = (parsed["exl3_3_count"] as? Number)?.toInt() ?: 0
        val errMsg = (parsed["error"] as? String).orEmpty()

        if (!valid || totalBytes <= 0L || (exl3_2 + exl3_3) <= 0 || exl3Layers <= 0) {
            return LocalCheckpointResult.Rejected(
                dir,
                errMsg.ifBlank { "Native checkpoint structural validation failed" },
            )
        }

        val shaHex = computeMetadataFingerprintSha256(dir)
        return LocalCheckpointResult.Verified(
            modelDir = dir,
            totalWeightBytes = totalBytes,
            fingerprintSha256Hex = shaHex,
            exl3Layers = exl3Layers,
            exl3TwoBitCount = exl3_2,
            exl3ThreeBitCount = exl3_3,
        )
    }

    private fun isAuxiliaryMediaWorkerDir(dir: File): Boolean {
        val name = dir.name.lowercase()
        if (name.startsWith("kokoro") || name.startsWith("sdxs") || name.startsWith("fast_talker") ||
            name.startsWith("tts") || name.startsWith("whisper") || name.startsWith("music")
        ) {
            return true
        }
        val files = dir.listFiles() ?: return false
        val hasAuxModel = files.any { it.isFile && (it.name.endsWith(".onnx") || it.name.endsWith(".gguf")) }
        val hasExl3Markers = File(dir, "hf_quant_config.json").exists() ||
            File(dir, "model.safetensors.index.json").exists()
        return hasAuxModel && !hasExl3Markers
    }

    private fun looksLikeCheckpointCandidate(dir: File): Boolean {
        if (isAuxiliaryMediaWorkerDir(dir)) return false
        return REQUIRED_FILES.any { File(dir, it).exists() }
    }

    private fun computeMetadataFingerprintSha256(dir: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(16 * 1024)
        for (name in REQUIRED_FILES) {
            val f = File(dir, name)
            digest.update(name.toByteArray(Charsets.UTF_8))
            digest.update(byteArrayOf(0))
            f.inputStream().use { ins ->
                while (true) {
                    val n = ins.read(buf)
                    if (n <= 0) break
                    digest.update(buf, 0, n)
                }
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    companion object {
        private const val MIN_METADATA_FILE_BYTES = 16L
        val REQUIRED_FILES = listOf(
            "config.json",
            "hf_quant_config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "chat_template.jinja",
        )
    }
}
