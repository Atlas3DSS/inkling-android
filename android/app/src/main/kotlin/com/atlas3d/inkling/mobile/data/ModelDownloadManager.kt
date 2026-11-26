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
    data class Ready(
        val modelFile: File,
        val verifiedBytes: Long,
        val verifiedSha256Hex: String,
    ) : ModelAvailability()

    data class Error(val message: String, val downloadedBytes: Long, val expectedBytes: Long) : ModelAvailability()
}

/**
 * Resumable HTTP Range downloader for single-model onboarding (`Inkling-2-Mini EXL3 9 GB`).
 * Strictly requires both a pinned expected byte size and a verified 64-char SHA-256 digest
 * across new, existing/sideloaded, and resumed `.part` files before reporting [ModelAvailability.Ready].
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
        val part = partFile()
        if (!spec.hasPinnedArtifact()) {
            val existingSize = when {
                target.isFile -> target.length()
                part.isFile -> part.length()
                else -> 0L
            }
            if (target.isFile || (part.isFile && part.length() > 0L)) {
                return ModelAvailability.Error(
                    message = "Model artifact size and SHA-256 digest are not pinned yet.",
                    downloadedBytes = existingSize,
                    expectedBytes = spec.expectedBytes,
                )
            }
            return ModelAvailability.NotDownloaded
        }

        if (target.isFile) {
            return verifyExistingTarget(target)
        }
        if (part.isFile && part.length() > 0L) {
            val partLen = part.length()
            if (partLen > spec.expectedBytes) {
                return ModelAvailability.Error(
                    message = "Partial file size ($partLen bytes) exceeds pinned size (${spec.expectedBytes} bytes).",
                    downloadedBytes = partLen,
                    expectedBytes = spec.expectedBytes,
                )
            }
            return ModelAvailability.PartialResumeAvailable(
                downloadedBytes = partLen,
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
        if (!spec.hasPinnedArtifact()) {
            val err = ModelAvailability.Error(
                message = "Model artifact size and SHA-256 digest are not pinned yet.",
                downloadedBytes = existingArtifactLength(),
                expectedBytes = spec.expectedBytes,
            )
            onState(err)
            return err
        }

        val trimmed = urlString.trim()
        val target = targetFile()
        if (target.isFile) {
            onState(ModelAvailability.Verifying)
            val checked = verifyExistingTarget(target)
            if (checked is ModelAvailability.Ready || trimmed.isEmpty()) {
                onState(checked)
                return checked
            }
            // Explicit mirror retry on a corrupt final file discards it and fetches a fresh copy.
            target.delete()
        }

        val part = partFile()
        if (part.isFile) {
            val partLen = part.length()
            if (partLen == spec.expectedBytes) {
                onState(ModelAvailability.Verifying)
                val partChecked = verifyPinnedArtifact(part)
                if (partChecked is ModelAvailability.Ready) {
                    val promoted = promoteVerifiedPart(part, target)
                    onState(promoted)
                    return promoted
                }
                if (trimmed.isEmpty()) {
                    onState(partChecked)
                    return partChecked
                }
                part.delete()
            } else if (partLen > spec.expectedBytes) {
                val overErr = ModelAvailability.Error(
                    message = "Partial file size ($partLen bytes) exceeds pinned size (${spec.expectedBytes} bytes).",
                    downloadedBytes = partLen,
                    expectedBytes = spec.expectedBytes,
                )
                if (trimmed.isEmpty()) {
                    onState(overErr)
                    return overErr
                }
                part.delete()
            }
        }

        if (trimmed.isEmpty()) {
            val err = ModelAvailability.Error(
                message = "No mirror URL configured yet. Open UI Preview or paste a verified checkpoint URL.",
                downloadedBytes = part.takeIf { it.isFile }?.length() ?: 0L,
                expectedBytes = spec.expectedBytes,
            )
            onState(err)
            return err
        }

        var existing = if (part.isFile) part.length() else 0L
        var conn: HttpURLConnection? = null
        try {
            conn = (URL(trimmed).openConnection() as HttpURLConnection).apply {
                connectTimeout = 20_000
                readTimeout = 30_000
                instanceFollowRedirects = true
                if (existing > 0L && existing < spec.expectedBytes) {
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
            if (!resumeAccepted && code == HttpURLConnection.HTTP_OK) {
                existing = 0L
            }

            val contentLen = conn.contentLengthLong
            val totalExpected = when {
                resumeAccepted && contentLen > 0L -> existing + contentLen
                contentLen > 0L -> contentLen
                else -> spec.expectedBytes
            }
            if (totalExpected != spec.expectedBytes) {
                val err = ModelAvailability.Error(
                    message = "Server Content-Length total ($totalExpected bytes) does not match pinned size (${spec.expectedBytes} bytes).",
                    downloadedBytes = existing,
                    expectedBytes = spec.expectedBytes,
                )
                onState(err)
                return err
            }

            var downloaded = existing
            if (existing < spec.expectedBytes || !resumeAccepted) {
                onState(ModelAvailability.Downloading(downloaded, spec.expectedBytes))
                conn.inputStream.use { input ->
                    FileOutputStream(part, resumeAccepted).use { output ->
                        val buf = ByteArray(64 * 1024)
                        var lastEmit = 0L
                        while (true) {
                            if (canceled.get()) {
                                output.flush()
                                val paused = ModelAvailability.PartialResumeAvailable(downloaded, spec.expectedBytes)
                                onState(paused)
                                return paused
                            }
                            val read = input.read(buf)
                            if (read <= 0) break
                            output.write(buf, 0, read)
                            downloaded += read
                            if (downloaded > spec.expectedBytes) {
                                output.flush()
                                val err = ModelAvailability.Error(
                                    message = "Downloaded size ($downloaded bytes) exceeded pinned size (${spec.expectedBytes} bytes).",
                                    downloadedBytes = downloaded,
                                    expectedBytes = spec.expectedBytes,
                                )
                                onState(err)
                                return err
                            }
                            val now = System.currentTimeMillis()
                            if (now - lastEmit >= 120L) {
                                lastEmit = now
                                onState(ModelAvailability.Downloading(downloaded, spec.expectedBytes))
                            }
                        }
                        output.flush()
                        runCatching { output.fd.sync() }
                    }
                }
            }

            onState(ModelAvailability.Verifying)
            val checked = verifyPinnedArtifact(part)
            if (checked !is ModelAvailability.Ready) {
                onState(checked)
                return checked
            }

            val finalState = promoteVerifiedPart(part, target)
            onState(finalState)
            return finalState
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

    private fun existingArtifactLength(): Long {
        val target = targetFile()
        if (target.isFile) return target.length()
        val part = partFile()
        return if (part.isFile) part.length() else 0L
    }

    private fun promoteVerifiedPart(part: File, target: File): ModelAvailability {
        if (target.exists()) target.delete()
        if (!part.renameTo(target)) {
            part.copyTo(target, overwrite = true)
            part.delete()
        }
        return verifyExistingTarget(target)
    }

    private fun verifyExistingTarget(target: File): ModelAvailability =
        verifyPinnedArtifact(target)

    private fun verifyPinnedArtifact(candidate: File): ModelAvailability {
        if (!spec.hasPinnedArtifact()) {
            return ModelAvailability.Error(
                message = "Model artifact size and SHA-256 digest are not pinned yet.",
                downloadedBytes = if (candidate.isFile) candidate.length() else 0L,
                expectedBytes = spec.expectedBytes,
            )
        }
        if (!candidate.isFile) {
            return ModelAvailability.NotDownloaded
        }
        val actualSize = candidate.length()
        if (actualSize != spec.expectedBytes) {
            return ModelAvailability.Error(
                message = "File size mismatch: got $actualSize bytes, expected ${spec.expectedBytes} bytes.",
                downloadedBytes = actualSize,
                expectedBytes = spec.expectedBytes,
            )
        }
        val actualHex = runCatching { sha256HexProvider(candidate) }.getOrDefault("")
        if (!actualHex.equals(spec.expectedSha256Hex, ignoreCase = true)) {
            return ModelAvailability.Error(
                message = "SHA-256 verification failed for ${candidate.name}.",
                downloadedBytes = actualSize,
                expectedBytes = spec.expectedBytes,
            )
        }
        return ModelAvailability.Ready(
            modelFile = candidate,
            verifiedBytes = actualSize,
            verifiedSha256Hex = actualHex.lowercase(),
        )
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
