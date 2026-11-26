package com.atlas3d.inkling.mobile

import com.atlas3d.inkling.mobile.data.ChatMessage
import com.atlas3d.inkling.mobile.data.ChatRole
import com.atlas3d.inkling.mobile.data.ConversationRecord
import com.atlas3d.inkling.mobile.data.ConversationStore
import com.atlas3d.inkling.mobile.data.ConversationStoreSnapshot
import com.atlas3d.inkling.mobile.data.ModelAvailability
import com.atlas3d.inkling.mobile.data.ModelCatalog
import com.atlas3d.inkling.mobile.data.ModelDownloadManager
import com.atlas3d.inkling.mobile.data.ModelSpec
import com.atlas3d.inkling.mobile.data.ThinkingMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.file.Files
import java.security.MessageDigest

class AppCoreUnitTest {

    private fun sha256Hex(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    private fun pinnedSpecFor(fileName: String, payload: ByteArray): ModelSpec =
        ModelSpec(
            id = "test-model",
            displayName = "Test",
            quantSummary = "EXL3",
            fileName = fileName,
            expectedBytes = payload.size.toLong(),
            expectedSha256Hex = sha256Hex(payload),
            defaultDownloadUrl = "",
        )

    private fun startHttpServer(payload: ByteArray, forceStatus: Int? = null): Pair<ServerSocket, Thread> {
        val server = ServerSocket(0, 1, InetAddress.getByName("127.0.0.1"))
        val thread = Thread {
            runCatching {
                server.accept().use { socket ->
                    val reader = BufferedReader(InputStreamReader(socket.getInputStream(), Charsets.US_ASCII))
                    var rangeHeader: String? = null
                    while (true) {
                        val line = reader.readLine() ?: break
                        if (line.isEmpty()) break
                        if (line.startsWith("Range:", ignoreCase = true)) {
                            rangeHeader = line.substringAfter(':').trim()
                        }
                    }
                    val out = socket.getOutputStream()
                    if (forceStatus != null && forceStatus != 200 && forceStatus != 206) {
                        out.write("HTTP/1.1 $forceStatus Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".toByteArray(Charsets.US_ASCII))
                    } else if (rangeHeader != null && rangeHeader!!.startsWith("bytes=")) {
                        val start = rangeHeader!!.removePrefix("bytes=").substringBefore('-').toInt()
                        val slice = payload.copyOfRange(start, payload.size)
                        val headers = buildString {
                            append("HTTP/1.1 206 Partial Content\r\n")
                            append("Content-Length: ${slice.size}\r\n")
                            append("Content-Range: bytes $start-${payload.size - 1}/${payload.size}\r\n")
                            append("Connection: close\r\n\r\n")
                        }
                        out.write(headers.toByteArray(Charsets.US_ASCII))
                        out.write(slice)
                    } else {
                        val headers = buildString {
                            append("HTTP/1.1 200 OK\r\n")
                            append("Content-Length: ${payload.size}\r\n")
                            append("Connection: close\r\n\r\n")
                        }
                        out.write(headers.toByteArray(Charsets.US_ASCII))
                        out.write(payload)
                    }
                    out.flush()
                }
            }
        }.apply {
            isDaemon = true
            start()
        }
        return server to thread
    }

    @Test
    fun unpinnedCatalogRejectsOneByteFileOnBothEntryPoints() {
        val dir = Files.createTempDirectory("atlas_unpinned_test").toFile()
        try {
            assertFalse(ModelCatalog.PrimaryModel.hasPinnedArtifact())
            val modelsDir = File(dir, "models").apply { mkdirs() }
            val mgr = ModelDownloadManager(modelsDir, ModelCatalog.PrimaryModel)
            mgr.targetFile().writeBytes(byteArrayOf(0x42))

            assertTrue(mgr.inspectInitialState() is ModelAvailability.Error)
            assertTrue(mgr.downloadOrResume("http://127.0.0.1:9/ignored") { } is ModelAvailability.Error)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun existingFileRequiresPinnedExactSizeAndDigest() {
        val dir = Files.createTempDirectory("atlas_existing_test").toFile()
        try {
            val payload = "Atlas3DSS-Pinned-Existing-Payload".toByteArray(Charsets.UTF_8)
            val spec = pinnedSpecFor("model.ingine", payload)
            val modelsDir = File(dir, "models").apply { mkdirs() }
            val mgr = ModelDownloadManager(modelsDir, spec)

            // 1-byte file rejected on both inspect and downloadOrResume
            mgr.targetFile().writeBytes(byteArrayOf(1))
            assertTrue(mgr.inspectInitialState() is ModelAvailability.Error)
            assertTrue(mgr.downloadOrResume("") { } is ModelAvailability.Error)

            // Same-size corrupt digest rejected on both
            val wrongDigest = ByteArray(payload.size) { 0x55 }
            mgr.targetFile().writeBytes(wrongDigest)
            assertTrue(mgr.inspectInitialState() is ModelAvailability.Error)
            assertTrue(mgr.downloadOrResume("") { } is ModelAvailability.Error)

            // Exact size + exact digest accepted
            mgr.targetFile().writeBytes(payload)
            val readyInspect = mgr.inspectInitialState()
            assertTrue(readyInspect is ModelAvailability.Ready)
            assertEquals(payload.size.toLong(), (readyInspect as ModelAvailability.Ready).verifiedBytes)
            assertEquals(spec.expectedSha256Hex, readyInspect.verifiedSha256Hex)
            assertTrue(mgr.downloadOrResume("") { } is ModelAvailability.Ready)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun newDownloadVerifiesSizeAndDigestAndRejectsBadDigest() {
        val dir = Files.createTempDirectory("atlas_new_dl_test").toFile()
        val payload = "Atlas3DSS-Inkling2Mini-FreshDownload".toByteArray(Charsets.UTF_8)
        val (goodServer, goodThread) = startHttpServer(payload)
        val badPayload = ByteArray(payload.size) { 0x2A }
        val (badServer, badThread) = startHttpServer(badPayload)
        try {
            val spec = pinnedSpecFor("model.ingine", payload)

            val badDir = File(dir, "bad").apply { mkdirs() }
            val badMgr = ModelDownloadManager(badDir, spec)
            val badRes = badMgr.downloadOrResume("http://127.0.0.1:${badServer.localPort}/m") { }
            assertTrue(badRes is ModelAvailability.Error)
            assertFalse(badMgr.targetFile().exists())

            val goodDir = File(dir, "good").apply { mkdirs() }
            val goodMgr = ModelDownloadManager(goodDir, spec)
            val goodRes = goodMgr.downloadOrResume("http://127.0.0.1:${goodServer.localPort}/m") { }
            assertTrue(goodRes is ModelAvailability.Ready)
            assertEquals(payload.toList(), goodMgr.targetFile().readBytes().toList())
        } finally {
            goodServer.close()
            badServer.close()
            goodThread.join(1000L)
            badThread.join(1000L)
            dir.deleteRecursively()
        }
    }

    @Test
    fun resumedDownloadVerifiesCombinedDigestAndRejectsCorruption() {
        val dir = Files.createTempDirectory("atlas_resume_dl_test").toFile()
        val payload = "Atlas3DSS-Inkling2Mini-EXL3-CheckpointPayload".toByteArray(Charsets.UTF_8)
        val split = 14
        val (goodServer, goodThread) = startHttpServer(payload)
        val (badServer, badThread) = startHttpServer(payload)
        try {
            val spec = pinnedSpecFor("model.ingine", payload)

            // Valid .part prefix + HTTP 206 tail -> Ready
            val goodDir = File(dir, "good_resume").apply { mkdirs() }
            val goodMgr = ModelDownloadManager(goodDir, spec)
            goodMgr.partFile().writeBytes(payload.copyOfRange(0, split))
            val partial = goodMgr.inspectInitialState()
            assertTrue(partial is ModelAvailability.PartialResumeAvailable)
            assertEquals(split.toLong(), (partial as ModelAvailability.PartialResumeAvailable).downloadedBytes)
            val res = goodMgr.downloadOrResume("http://127.0.0.1:${goodServer.localPort}/m") { }
            assertTrue(res is ModelAvailability.Ready)
            assertEquals(payload.toList(), goodMgr.targetFile().readBytes().toList())

            // Corrupted .part prefix + HTTP 206 tail -> same length, bad digest -> Error
            val badDir = File(dir, "bad_resume").apply { mkdirs() }
            val badMgr = ModelDownloadManager(badDir, spec)
            badMgr.partFile().writeBytes(ByteArray(split) { 0x7F })
            val badRes = badMgr.downloadOrResume("http://127.0.0.1:${badServer.localPort}/m") { }
            assertTrue(badRes is ModelAvailability.Error)
            assertFalse(badMgr.targetFile().exists())

            // Oversized .part rejected
            val overDir = File(dir, "over_resume").apply { mkdirs() }
            val overMgr = ModelDownloadManager(overDir, spec)
            overMgr.partFile().writeBytes(ByteArray(payload.size + 1) { 0x11 })
            assertTrue(overMgr.inspectInitialState() is ModelAvailability.Error)
            assertTrue(overMgr.downloadOrResume("http://127.0.0.1:9/m") { } is ModelAvailability.Error)
        } finally {
            goodServer.close()
            badServer.close()
            goodThread.join(1000L)
            badThread.join(1000L)
            dir.deleteRecursively()
        }
    }

    @Test
    fun conversationStoreRoundTripsAtomicTranscriptsAndAttachments() {
        val dir = Files.createTempDirectory("atlas_conv_test").toFile()
        try {
            val storeFile = File(dir, "conversations_v1.json")
            val store = ConversationStore(storeFile)
            val conv = ConversationRecord(
                id = "conv-123",
                title = "Wheel Fitment Check",
                updatedAtMs = 1700000005000L,
                thinkingMode = ThinkingMode.MEDIUM,
                kvCheckpointPath = null,
                kvCursorPos = 0,
                messages = listOf(
                    ChatMessage(
                        id = "u-1",
                        role = ChatRole.USER,
                        text = "Inspect \"escaped\" quote\nand newline",
                        attachmentUri = "content://media/external/images/42",
                        timestampMs = 1700000001000L,
                    ),
                    ChatMessage(
                        id = "a-1",
                        role = ChatRole.ASSISTANT,
                        text = "[UI Preview — Inference Not Wired] Saved locally.",
                        thinkingSummary = "Preview only · Thinking setting: Med",
                        timestampMs = 1700000005000L,
                    ),
                ),
            )
            store.save(ConversationStoreSnapshot("conv-123", listOf(conv)))

            val reloaded = ConversationStore(storeFile).load()
            assertEquals("conv-123", reloaded.activeConversationId)
            assertEquals(1, reloaded.conversations.size)
            val r = reloaded.conversations.first()
            assertEquals(ThinkingMode.MEDIUM, r.thinkingMode)
            assertEquals(0, r.kvCursorPos)
            assertEquals(2, r.messages.size)
            assertEquals("content://media/external/images/42", r.messages[0].attachmentUri)
            assertEquals("Inspect \"escaped\" quote\nand newline", r.messages[0].text)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun thinkingModeDefaultsSafely() {
        assertEquals(ThinkingMode.OFF, ThinkingMode.fromName("off"))
        assertEquals(ThinkingMode.LOW, ThinkingMode.fromName("unknown"))
        assertNotNull(ThinkingMode.MEDIUM.label)
    }
}
