package com.atlas3d.inkling.mobile

import com.atlas3d.inkling.mobile.data.ChatMessage
import com.atlas3d.inkling.mobile.data.ChatRole
import com.atlas3d.inkling.mobile.data.ConversationRecord
import com.atlas3d.inkling.mobile.data.ConversationStore
import com.atlas3d.inkling.mobile.data.ConversationStoreSnapshot
import com.atlas3d.inkling.mobile.data.ModelAvailability
import com.atlas3d.inkling.mobile.data.ModelDownloadManager
import com.atlas3d.inkling.mobile.data.ModelSpec
import com.atlas3d.inkling.mobile.data.ThinkingMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.file.Files

class AppCoreUnitTest {

    @Test
    fun conversationStoreRoundTripsAtomicKvAndAttachments() {
        val dir = Files.createTempDirectory("atlas_conv_test").toFile()
        try {
            val storeFile = File(dir, "conversations_v1.json")
            val store = ConversationStore(storeFile)
            val conv = ConversationRecord(
                id = "conv-123",
                title = "Wheel Fitment Check",
                updatedAtMs = 1700000005000L,
                thinkingMode = ThinkingMode.MEDIUM,
                kvCheckpointPath = "/tmp/conv-123.kv_ckpt_v1",
                kvCursorPos = 48,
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
                        text = "Looks solid on-device.",
                        thinkingSummary = "Thinking: Med",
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
            assertEquals("/tmp/conv-123.kv_ckpt_v1", r.kvCheckpointPath)
            assertEquals(48, r.kvCursorPos)
            assertEquals(2, r.messages.size)
            assertEquals("content://media/external/images/42", r.messages[0].attachmentUri)
            assertEquals("Inspect \"escaped\" quote\nand newline", r.messages[0].text)
            assertEquals("Thinking: Med", r.messages[1].thinkingSummary)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun modelDownloadManagerResumesPartFileViaHttpRange() {
        val dir = Files.createTempDirectory("atlas_dl_test").toFile()
        val payload = "Atlas3DSS-Inkling2Mini-EXL3-CheckpointPayload".toByteArray(Charsets.UTF_8)
        val split = 14
        val server = ServerSocket(0, 1, InetAddress.getByName("127.0.0.1"))
        val serverThread = Thread {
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
                    if (rangeHeader != null && rangeHeader!!.startsWith("bytes=")) {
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
        try {
            val partDir = File(dir, "models").apply { mkdirs() }
            val spec = ModelSpec(
                id = "test-model",
                displayName = "Test",
                quantSummary = "EXL3",
                fileName = "model.ingine",
                expectedBytes = payload.size.toLong(),
                expectedSha256Hex = "",
                defaultDownloadUrl = "",
            )
            val mgr = ModelDownloadManager(partDir, spec)
            mgr.partFile().writeBytes(payload.copyOfRange(0, split))

            val partial = mgr.inspectInitialState()
            assertTrue(partial is ModelAvailability.PartialResumeAvailable)
            assertEquals(split.toLong(), (partial as ModelAvailability.PartialResumeAvailable).downloadedBytes)

            val url = "http://127.0.0.1:${server.localPort}/model.ingine"
            val result = mgr.downloadOrResume(url) { }
            assertTrue(result is ModelAvailability.Ready)
            assertEquals(payload.toList(), mgr.targetFile().readBytes().toList())
        } finally {
            server.close()
            serverThread.join(1000L)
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
