package com.atlas3d.inkling.mobile.data

import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean

sealed class ModelAvailability {
    data object NotDownloaded : ModelAvailability()
    data class PartialResumeAvailable(val downloadedBytes: Long, val expectedBytes: Long) : ModelAvailability()
    data class Downloading(val downloadedBytes: Long, val totalBytes: Long) : ModelAvailability()
    data object Verifying : ModelAvailability()
    data class Ready(val modelFile: File, val isPreviewMode: Boolean = false) : ModelAvailability()
    data class Error(val message: String, val downloadedBytes: Long, val expectedBytes: Long) : ModelAvailability()
}

/**
 * Resumable HTTP Range downloader for single-model onboarding (`Inkling-2-Mini EXL3 9 GB`).
 * Supports interrupted `.part` resume, local sideloaded checkpoint detection, and native/JVM SHA-256 verification.
 */
class ModelDownloadManager(
    private val modelsDir: File,
    private val spec: ModelSpec = ModelCatalog.PrimaryModel,
    private val sha256HexProvider: (File) -> String = ::computeSha256Java,
) {
    private val canceled = AtomicBoolean(false)

    fun targetFile(): File = File(modelsDir, spec.fileName)
    fun partFile(): File = File(modelsDir, "${spec.fileName}.part")

    fun inspectInitialState(): ModelAvailability {
        val target = targetFile()
        if (target.isFile && target.length() > 0L) {
            return ModelAvailability.Ready(modelFile = target, isPreviewMode = false)
        }
        val part = partFile()
        if (part.isFile && part.length() > 0L) {
            return ModelAvailability.PartialResumeAvailable(
                downloadedBytes = part.length(),
                expectedBytes = spec.expectedBytes,
            )
        }
        return ModelAvailability.NotDownloaded
    }

    fun requestCancel() {
        canceled.set(true)
    }

    fun downloadOrResume(
        urlString: String,
        onState: (ModelAvailability) -> Unit,
    ): ModelAvailability {
        canceled.set(false)
        if (!modelsDir.exists()) {
            modelsDir.mkdirs()
        }
        val target = targetFile()
        if (target.isFile && target.length() > 0L) {
            val ready = ModelAvailability.Ready(modelFile = target, isPreviewMode = false)
            onState(ready)
            return ready
        }
        val trimmed = urlString.trim()
        if (trimmed.isEmpty()) {
            val err = ModelAvailability.Error(
                message = "No mirror URL configured yet. Use Sideload / Local Preview or paste a checkpoint URL.",
                downloadedBytes = partFile().takeIf { it.isFile }?.length() ?: 0L,
                expectedBytes = spec.expectedBytes,
            )
            onState(err)
            return err
        }

        val part = partFile()
        var existing = if (part.isFile) part.length() else 0L
        var conn: HttpURLConnection? = null
        try {
            conn = (URL(trimmed).openConnection() as HttpURLConnection).apply {
                connectTimeout = 20_000
                readTimeout = 30_000
                instanceFollowRedirects = true
                if (existing > 0L) {
                    setRequestProperty("Range", "bytes=$existing-")
                }
            }
            val code = conn.responseCode
            val resumeAccepted = (code == HttpURLConnection.HTTP_PARTIAL && existing > 0L)
            if (!resumeAccepted && code != HttpURLConnection.HTTP_OK) {
                val err = ModelAvailability.Error(
                    message = "Download failed (HTTP $code)",
                    downloadedBytes = existing,
                    expectedBytes = spec.expectedBytes,
                )
                onState(err)
                return err
            }
            if (!resumeAccepted) {
                existing = 0L
            }

            val contentLen = conn.contentLengthLong
            val totalExpected = when {
                resumeAccepted && contentLen > 0L -> existing + contentLen
                contentLen > 0L -> contentLen
                else -> spec.expectedBytes
            }

            var downloaded = existing
            onState(ModelAvailability.Downloading(downloaded, totalExpected))

            conn.inputStream.use { input ->
                FileOutputStream(part, resumeAccepted).use { output ->
                    val buf = ByteArray(64 * 1024)
                    var lastEmit = 0L
                    while (true) {
                        if (canceled.get()) {
                            output.flush()
                            val paused = ModelAvailability.PartialResumeAvailable(downloaded, totalExpected)
                            onState(paused)
                            return paused
                        }
                        val read = input.read(buf)
                        if (read <= 0) break
                        output.write(buf, 0, read)
                        downloaded += read
                        val now = System.currentTimeMillis()
                        if (now - lastEmit >= 120L) {
                            lastEmit = now
                            onState(ModelAvailability.Downloading(downloaded, totalExpected))
                        }
                    }
                    output.flush()
                    runCatching { output.fd.sync() }
                }
            }

            onState(ModelAvailability.Verifying)
            if (spec.expectedSha256Hex.isNotBlank()) {
                val actualHex = sha256HexProvider(part)
                if (!actualHex.equals(spec.expectedSha256Hex, ignoreCase = true)) {
                    val err = ModelAvailability.Error(
                        message = "Checksum mismatch; paused at $downloaded bytes for retry.",
                        downloadedBytes = downloaded,
                        expectedBytes = totalExpected,
                    )
                    onState(err)
                    return err
                }
            }
            if (!part.renameTo(target)) {
                part.copyTo(target, overwrite = true)
                part.delete()
            }
            val ready = ModelAvailability.Ready(modelFile = target, isPreviewMode = false)
            onState(ready)
            return ready
        } catch (t: Throwable) {
            val saved = if (part.isFile) part.length() else existing
            val err = ModelAvailability.Error(
                message = t.message ?: "Download interrupted",
                downloadedBytes = saved,
                expectedBytes = spec.expectedBytes,
            )
            onState(err)
            return err
        } finally {
            conn?.disconnect()
        }
    }

    companion object {
        fun computeSha256Java(file: File): String {
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buf = ByteArray(64 * 1024)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    digest.update(buf, 0, n)
                }
            }
            return digest.digest().joinToString("") { "%02x".format(it) }
        }
    }
}
