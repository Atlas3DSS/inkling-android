package com.atlas3d.inkling.mobile.data

import com.atlas3d.inkling.mobile.runtime.MiniJson
import java.io.File

data class FsVerityFileProbe(
    val supported: Boolean = false,
    val verified: Boolean = false,
    val immutable: Boolean = false,
    val dev: Long = 0L,
    val ino: Long = 0L,
    val size: Long = 0L,
    val fsVeritySha256Hex: String = "",
    val error: String = "",
)

data class ReceiptSealResult(
    val sealed: Boolean,
    val reason: String = "",
)

/**
 * Cryptographic repeat-launch receipt store binding a full `INGINE_MODEL_PKG_V2` SHA-256
 * package digest ONLY to kernel-enforced `fs-verity` SHA-256 Merkle digests across all 7
 * pinned model files inside app-private storage, plus app install generation (`versionCode` +
 * `lastUpdateTime`).
 *
 * Security invariant:
 * - Size, stat, or head/tail samples alone NEVER certify interior bytes for KV resume.
 * - Any replacement, app update, backup restore, external path, or unsupported/unsealed
 *   `fs-verity` file invalidates the receipt and forces full 9.63 GB SHA-256 verification.
 */
class VerifiedPackageReceiptStore(
    private val receiptFile: File,
    private val measureFsVerity: (File) -> FsVerityFileProbe,
    private val enableAndMeasureFsVerity: (File) -> FsVerityFileProbe,
) {
    fun readVerifiedPackageSha256(
        modelDir: File,
        allowedPrivateRoot: File,
        appVersionCode: Long,
        appLastUpdateTimeMs: Long,
    ): String? {
        if (!receiptFile.isFile) return null
        val canonicalModel = runCatching { modelDir.canonicalFile }.getOrNull() ?: return null
        val canonicalRoot = runCatching { allowedPrivateRoot.canonicalFile }.getOrNull() ?: return null
        if (!isStrictlyInside(canonicalModel, canonicalRoot)) {
            clear()
            return null
        }

        val root = runCatching { MiniJson.parseObject(receiptFile.readText()) }.getOrNull() ?: run {
            clear()
            return null
        }
        val schema = (root["schema"] as? Number)?.toInt() ?: 0
        val proofType = root["proof_type"] as? String ?: ""
        val storedDir = root["model_dir"] as? String ?: ""
        val storedVersion = (root["app_version_code"] as? Number)?.toLong() ?: -1L
        val storedUpdateMs = (root["app_last_update_ms"] as? Number)?.toLong() ?: -1L
        val pkgSha = (root["package_sha256"] as? String).orEmpty()
        @Suppress("UNCHECKED_CAST")
        val filesList = root["files"] as? List<Map<String, Any?>>

        if (schema != SCHEMA_VERSION ||
            proofType != PROOF_TYPE_FS_VERITY ||
            storedDir != canonicalModel.path ||
            storedVersion != appVersionCode ||
            storedUpdateMs != appLastUpdateTimeMs ||
            !ModelSpec.isValidSha256Hex(pkgSha) ||
            filesList == null ||
            filesList.size != PINNED_FILES.size
        ) {
            clear()
            return null
        }

        val byName = filesList.associateBy { it["name"] as? String ?: "" }
        for (name in PINNED_FILES) {
            val rec = byName[name] ?: run {
                clear()
                return null
            }
            val file = File(canonicalModel, name)
            if (!file.isFile) {
                clear()
                return null
            }
            val expectedDev = (rec["dev"] as? Number)?.toLong() ?: -1L
            val expectedIno = (rec["ino"] as? Number)?.toLong() ?: -1L
            val expectedSize = (rec["size"] as? Number)?.toLong() ?: -1L
            val expectedVerity = (rec["fsverity_sha256"] as? String).orEmpty()
            if (expectedSize <= 0L || !ModelSpec.isValidSha256Hex(expectedVerity)) {
                clear()
                return null
            }

            val probe = measureFsVerity(file)
            if (!probe.supported ||
                !probe.verified ||
                !probe.immutable ||
                probe.dev != expectedDev ||
                probe.ino != expectedIno ||
                probe.size != expectedSize ||
                !probe.fsVeritySha256Hex.equals(expectedVerity, ignoreCase = true)
            ) {
                clear()
                return null
            }
        }
        return pkgSha.lowercase()
    }

    fun sealAndWriteReceipt(
        modelDir: File,
        allowedPrivateRoot: File,
        appVersionCode: Long,
        appLastUpdateTimeMs: Long,
        packageSha256Hex: String,
    ): ReceiptSealResult {
        clear()
        if (!ModelSpec.isValidSha256Hex(packageSha256Hex)) {
            return ReceiptSealResult(false, "invalid package SHA-256")
        }
        val canonicalModel = runCatching { modelDir.canonicalFile }.getOrNull()
            ?: return ReceiptSealResult(false, "cannot canonicalize model_dir")
        val canonicalRoot = runCatching { allowedPrivateRoot.canonicalFile }.getOrNull()
            ?: return ReceiptSealResult(false, "cannot canonicalize private root")
        if (!isStrictlyInside(canonicalModel, canonicalRoot)) {
            return ReceiptSealResult(false, "model_dir outside app-private storage; fs-verity receipt refused")
        }

        val entries = mutableListOf<String>()
        // Seal smallest metadata files first so an unsupported kernel/SELinux fails in <1 ms
        // before attempting fs-verity on multi-GB safetensors shards.
        for (name in PINNED_FILES) {
            val file = File(canonicalModel, name)
            if (!file.isFile) {
                return ReceiptSealResult(false, "missing pinned file: $name")
            }
            val probe = enableAndMeasureFsVerity(file)
            if (!probe.supported || !probe.verified || !probe.immutable || !ModelSpec.isValidSha256Hex(probe.fsVeritySha256Hex)) {
                return ReceiptSealResult(
                    false,
                    probe.error.ifBlank { "kernel fs-verity immutability unavailable for $name" },
                )
            }
            entries += buildString {
                append("""{"name":"${escapeJson(name)}",""")
                append(""""dev":${probe.dev},"ino":${probe.ino},"size":${probe.size},""")
                append(""""fsverity_sha256":"${probe.fsVeritySha256Hex.lowercase()}"}""")
            }
        }

        val json = buildString {
            append("""{"schema":$SCHEMA_VERSION,"proof_type":"$PROOF_TYPE_FS_VERITY",""")
            append(""""model_dir":"${escapeJson(canonicalModel.path)}",""")
            append(""""app_version_code":$appVersionCode,"app_last_update_ms":$appLastUpdateTimeMs,""")
            append(""""package_sha256":"${packageSha256Hex.lowercase()}",""")
            append(""""files":[${entries.joinToString(",")}]}""")
        }
        receiptFile.parentFile?.mkdirs()
        val tmp = File(receiptFile.parentFile, "${receiptFile.name}.tmp")
        tmp.writeText(json)
        if (!tmp.renameTo(receiptFile)) {
            tmp.copyTo(receiptFile, overwrite = true)
            tmp.delete()
        }
        return ReceiptSealResult(true, "kernel fs-verity sealed across ${PINNED_FILES.size} pinned files")
    }

    fun clear() {
        runCatching { if (receiptFile.exists()) receiptFile.delete() }
    }

    companion object {
        const val SCHEMA_VERSION = 2
        const val PROOF_TYPE_FS_VERITY = "kernel_fs_verity_sha256"

        val PINNED_FILES = listOf(
            "config.json",
            "hf_quant_config.json",
            "model.safetensors.index.json",
            "chat_template.jinja",
            "tokenizer.json",
            "model-00002-of-00002.safetensors",
            "model-00001-of-00002.safetensors",
        )

        fun parseProbeJson(raw: String): FsVerityFileProbe {
            val obj = runCatching { MiniJson.parseObject(raw) }.getOrNull()
                ?: return FsVerityFileProbe(error = "malformed fs-verity probe json")
            return FsVerityFileProbe(
                supported = obj["supported"] as? Boolean ?: false,
                verified = obj["verified"] as? Boolean ?: false,
                immutable = obj["immutable"] as? Boolean ?: false,
                dev = (obj["dev"] as? Number)?.toLong() ?: 0L,
                ino = (obj["ino"] as? Number)?.toLong() ?: 0L,
                size = (obj["size"] as? Number)?.toLong() ?: 0L,
                fsVeritySha256Hex = (obj["fsverity_sha256"] as? String).orEmpty(),
                error = (obj["error"] as? String).orEmpty(),
            )
        }

        private fun isStrictlyInside(target: File, root: File): Boolean {
            val rootPath = if (root.path.endsWith(File.separator)) root.path else root.path + File.separator
            return target.path == root.path || target.path.startsWith(rootPath)
        }

        private fun escapeJson(s: String): String =
            s.replace("\\", "\\\\").replace("\"", "\\\"")
    }
}
