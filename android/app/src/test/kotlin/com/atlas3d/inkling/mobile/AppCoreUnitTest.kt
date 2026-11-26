package com.atlas3d.inkling.mobile

import com.atlas3d.inkling.mobile.data.ChatMessage
import com.atlas3d.inkling.mobile.data.ChatRole
import com.atlas3d.inkling.mobile.data.ConversationRecord
import com.atlas3d.inkling.mobile.data.ConversationStore
import com.atlas3d.inkling.mobile.data.ConversationStoreSnapshot
import com.atlas3d.inkling.mobile.data.LocalCheckpointDetector
import com.atlas3d.inkling.mobile.data.LocalCheckpointResult
import com.atlas3d.inkling.mobile.data.ModelAvailability
import com.atlas3d.inkling.mobile.data.ModelCatalog
import com.atlas3d.inkling.mobile.data.ModelDownloadManager
import com.atlas3d.inkling.mobile.data.ModelManifestSpec
import com.atlas3d.inkling.mobile.data.ModelSpec
import com.atlas3d.inkling.mobile.data.PinnedFileSpec
import com.atlas3d.inkling.mobile.data.ThinkingMode
import com.atlas3d.inkling.mobile.data.FsVerityFileProbe
import com.atlas3d.inkling.mobile.data.VerifiedPackageReceiptStore
import com.atlas3d.inkling.mobile.runtime.ArrayRoutingMode
import com.atlas3d.inkling.mobile.runtime.ChatRuntimeCoordinator
import com.atlas3d.inkling.mobile.runtime.ChatWireMessage
import com.atlas3d.inkling.mobile.runtime.DeviceMemoryBudget
import com.atlas3d.inkling.mobile.runtime.FastTalkerCoordinator
import com.atlas3d.inkling.mobile.runtime.FastTalkerRuntime
import com.atlas3d.inkling.mobile.runtime.HomeBrainClient
import com.atlas3d.inkling.mobile.runtime.HomeBrainConfig
import com.atlas3d.inkling.mobile.runtime.HomeBrainConfigStore
import com.atlas3d.inkling.mobile.runtime.InferenceRuntime
import com.atlas3d.inkling.mobile.runtime.MiniJson
import com.atlas3d.inkling.mobile.runtime.ModelLoadProgressCallback
import com.atlas3d.inkling.mobile.runtime.NativeInferenceRuntime
import com.atlas3d.inkling.mobile.runtime.NativeToolCall
import com.atlas3d.inkling.mobile.runtime.RuntimeSessionStore
import com.atlas3d.inkling.mobile.runtime.TinyArrayTools
import com.atlas3d.inkling.mobile.runtime.TokenStreamCallback
import com.atlas3d.inkling.mobile.runtime.WebSearchTool
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.BufferedReader
import java.io.File
import java.io.InputStreamReader
import java.net.InetAddress
import java.net.ServerSocket
import java.nio.file.Files
import java.security.MessageDigest
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class AppCoreUnitTest {

    private data class RecordedHttpServer(
        val socket: ServerSocket,
        val thread: Thread,
        val requestCount: AtomicInteger,
        val requestedRanges: CopyOnWriteArrayList<String?>,
    ) : AutoCloseable {
        val port: Int get() = socket.localPort
        override fun close() {
            socket.close()
            thread.join(1000L)
        }
    }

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

    private fun startHttpServer(payload: ByteArray, forceStatus: Int? = null): RecordedHttpServer {
        val server = ServerSocket(0, 4, InetAddress.getByName("127.0.0.1"))
        val count = AtomicInteger(0)
        val ranges = CopyOnWriteArrayList<String?>()
        val thread = Thread {
            while (!server.isClosed) {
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
                        count.incrementAndGet()
                        ranges.add(rangeHeader)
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
            }
        }.apply {
            isDaemon = true
            start()
        }
        return RecordedHttpServer(server, thread, count, ranges)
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
        val goodServer = startHttpServer(payload)
        val badPayload = ByteArray(payload.size) { 0x2A }
        val badServer = startHttpServer(badPayload)
        try {
            val spec = pinnedSpecFor("model.ingine", payload)

            val badDir = File(dir, "bad").apply { mkdirs() }
            val badMgr = ModelDownloadManager(badDir, spec)
            val badRes = badMgr.downloadOrResume("http://127.0.0.1:${badServer.port}/m") { }
            assertTrue(badRes is ModelAvailability.Error)
            assertFalse(badMgr.targetFile().exists())

            val goodDir = File(dir, "good").apply { mkdirs() }
            val goodMgr = ModelDownloadManager(goodDir, spec)
            val goodRes = goodMgr.downloadOrResume("http://127.0.0.1:${goodServer.port}/m") { }
            assertTrue(goodRes is ModelAvailability.Ready)
            assertEquals(payload.toList(), goodMgr.targetFile().readBytes().toList())
        } finally {
            goodServer.close()
            badServer.close()
            dir.deleteRecursively()
        }
    }

    @Test
    fun resumedDownloadVerifiesCombinedDigestAndRejectsCorruption() {
        val dir = Files.createTempDirectory("atlas_resume_dl_test").toFile()
        val payload = "Atlas3DSS-Inkling2Mini-EXL3-CheckpointPayload".toByteArray(Charsets.UTF_8)
        val split = 14
        val goodServer = startHttpServer(payload)
        val badServer = startHttpServer(payload)
        try {
            val spec = pinnedSpecFor("model.ingine", payload)

            // Valid .part prefix + HTTP 206 tail -> Ready
            val goodDir = File(dir, "good_resume").apply { mkdirs() }
            val goodMgr = ModelDownloadManager(goodDir, spec)
            goodMgr.partFile().writeBytes(payload.copyOfRange(0, split))
            val partial = goodMgr.inspectInitialState()
            assertTrue(partial is ModelAvailability.PartialResumeAvailable)
            assertEquals(split.toLong(), (partial as ModelAvailability.PartialResumeAvailable).downloadedBytes)
            val res = goodMgr.downloadOrResume("http://127.0.0.1:${goodServer.port}/m") { }
            assertTrue(res is ModelAvailability.Ready)
            assertEquals(payload.toList(), goodMgr.targetFile().readBytes().toList())

            // Corrupted .part prefix + HTTP 206 tail -> same length, bad digest -> Error
            val badDir = File(dir, "bad_resume").apply { mkdirs() }
            val badMgr = ModelDownloadManager(badDir, spec)
            badMgr.partFile().writeBytes(ByteArray(split) { 0x7F })
            val badRes = badMgr.downloadOrResume("http://127.0.0.1:${badServer.port}/m") { }
            assertTrue(badRes is ModelAvailability.Error)
            assertFalse(badMgr.targetFile().exists())

            // Oversized .part rejected offline & against unreachable mirror
            val overDir = File(dir, "over_resume").apply { mkdirs() }
            val overMgr = ModelDownloadManager(overDir, spec)
            overMgr.partFile().writeBytes(ByteArray(payload.size + 1) { 0x11 })
            assertTrue(overMgr.inspectInitialState() is ModelAvailability.Error)
            assertTrue(overMgr.downloadOrResume("") { } is ModelAvailability.Error)
            assertTrue(overMgr.downloadOrResume("http://127.0.0.1:9/m") { } is ModelAvailability.Error)
        } finally {
            goodServer.close()
            badServer.close()
            dir.deleteRecursively()
        }
    }

    @Test
    fun completeValidPartPromotesOfflineAndOnlineWithoutRequests() {
        val dir = Files.createTempDirectory("atlas_complete_part_test").toFile()
        val payload = "Atlas3DSS-Complete-Part-ZeroRequests".toByteArray(Charsets.UTF_8)
        val server = startHttpServer(payload)
        try {
            val spec = pinnedSpecFor("model.ingine", payload)

            // Offline promotion (empty URL)
            val offlineDir = File(dir, "offline").apply { mkdirs() }
            val offlineMgr = ModelDownloadManager(offlineDir, spec)
            offlineMgr.partFile().writeBytes(payload)
            val offlineRes = offlineMgr.downloadOrResume("") { }
            assertTrue(offlineRes is ModelAvailability.Ready)
            assertTrue(offlineMgr.targetFile().isFile)
            assertFalse(offlineMgr.partFile().exists())

            // Online promotion makes zero mirror requests
            val onlineDir = File(dir, "online").apply { mkdirs() }
            val onlineMgr = ModelDownloadManager(onlineDir, spec)
            onlineMgr.partFile().writeBytes(payload)
            val onlineRes = onlineMgr.downloadOrResume("http://127.0.0.1:${server.port}/m") { }
            assertTrue(onlineRes is ModelAvailability.Ready)
            assertEquals(0, server.requestCount.get())
            assertTrue(onlineMgr.targetFile().isFile)
            assertEquals(payload.toList(), onlineMgr.targetFile().readBytes().toList())
        } finally {
            server.close()
            dir.deleteRecursively()
        }
    }

    @Test
    fun completePartRepairsCorruptTargetWithoutMirror() {
        val dir = Files.createTempDirectory("atlas_local_recovery_test").toFile()
        try {
            val payload = "local checkpoint".toByteArray()
            val manager = ModelDownloadManager(dir, pinnedSpecFor("model.ingine", payload))
            manager.targetFile().writeBytes(ByteArray(payload.size))
            manager.partFile().writeBytes(payload)

            assertTrue(manager.inspectInitialState() is ModelAvailability.Error)
            assertTrue(manager.downloadOrResume("") { } is ModelAvailability.Ready)
            assertEquals(payload.toList(), manager.targetFile().readBytes().toList())
            assertFalse(manager.partFile().exists())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun corruptTargetOrCompletePartRecoversWhenMirrorUrlProvided() {
        val dir = Files.createTempDirectory("atlas_recovery_retry_test").toFile()
        val payload = "Atlas3DSS-Recovery-Retry-VerifiedPayload".toByteArray(Charsets.UTF_8)
        val server = startHttpServer(payload)
        try {
            val spec = pinnedSpecFor("model.ingine", payload)
            val url = "http://127.0.0.1:${server.port}/m"

            // Corrupt 1-byte final file recovers cleanly when mirror URL supplied
            val target1Dir = File(dir, "corrupt_1b").apply { mkdirs() }
            val mgr1 = ModelDownloadManager(target1Dir, spec)
            mgr1.targetFile().writeBytes(byteArrayOf(0x01))
            val res1 = mgr1.downloadOrResume(url) { }
            assertTrue(res1 is ModelAvailability.Ready)
            assertEquals(1, server.requestCount.get())
            assertEquals(payload.toList(), mgr1.targetFile().readBytes().toList())

            // Corrupt same-size final file recovers cleanly when mirror URL supplied
            val targetSameDir = File(dir, "corrupt_same").apply { mkdirs() }
            val mgr2 = ModelDownloadManager(targetSameDir, spec)
            mgr2.targetFile().writeBytes(ByteArray(payload.size) { 0x33 })
            val res2 = mgr2.downloadOrResume(url) { }
            assertTrue(res2 is ModelAvailability.Ready)
            assertEquals(2, server.requestCount.get())
            assertEquals(payload.toList(), mgr2.targetFile().readBytes().toList())

            // Complete corrupt .part fails offline and recovers via mirror URL
            val badPartDir = File(dir, "corrupt_part").apply { mkdirs() }
            val mgr3 = ModelDownloadManager(badPartDir, spec)
            mgr3.partFile().writeBytes(ByteArray(payload.size) { 0x44 })
            assertTrue(mgr3.downloadOrResume("") { } is ModelAvailability.Error)
            assertFalse(mgr3.targetFile().exists())
            val res3 = mgr3.downloadOrResume(url) { }
            assertTrue(res3 is ModelAvailability.Ready)
            assertEquals(3, server.requestCount.get())
            assertEquals(payload.toList(), mgr3.targetFile().readBytes().toList())
        } finally {
            server.close()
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

    @Test
    fun localCheckpointDetectorRejectsPartialOrOneByteAndAcceptsVerifiedDir() {
        val root = Files.createTempDirectory("atlas_ckpt_detect_test").toFile()
        try {
            val emptyModels = File(root, "empty_models").apply { mkdirs() }
            val detectorReject = LocalCheckpointDetector { dir ->
                """{"valid":true,"total_weight_bytes":9160000000,"exl3_layers":24,"exl3_2_count":28,"exl3_3_count":20,"error":""}"""
            }
            assertTrue(detectorReject.scan(listOf(emptyModels)) is LocalCheckpointResult.NoneFound)

            // 1-byte truncated files must fail before native accept
            val oneByteDir = File(root, "one_byte_dir").apply { mkdirs() }
            LocalCheckpointDetector.REQUIRED_FILES.forEach { File(oneByteDir, it).writeBytes(byteArrayOf(0x41)) }
            val oneByteRes = detectorReject.inspectDir(oneByteDir)
            assertTrue(oneByteRes is LocalCheckpointResult.Rejected)

            // Native structural failure rejects cleanly even if files are > 16 bytes
            val incompleteNativeDir = File(root, "bad_native_dir").apply { mkdirs() }
            LocalCheckpointDetector.REQUIRED_FILES.forEach { File(incompleteNativeDir, it).writeText("{\"dummy\":\"0123456789abcdef\"}") }
            val detectorFailNative = LocalCheckpointDetector { _ ->
                """{"valid":false,"error":"missing model shard","total_weight_bytes":0,"exl3_layers":0}"""
            }
            assertTrue(detectorFailNative.inspectDir(incompleteNativeDir) is LocalCheckpointResult.Rejected)

            // Complete validated checkpoint directory yields Ready + 64-hex fingerprint
            val verifiedRes = detectorReject.scan(listOf(File(root, "missing"), incompleteNativeDir))
            assertTrue(verifiedRes is LocalCheckpointResult.Verified)
            val v = verifiedRes as LocalCheckpointResult.Verified
            assertEquals(incompleteNativeDir.absolutePath, v.modelDir.absolutePath)
            assertEquals(9_160_000_000L, v.totalWeightBytes)
            assertEquals(24, v.exl3Layers)
            assertTrue(ModelSpec.isValidSha256Hex(v.fingerprintSha256Hex))
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun chatRuntimeCoordinatorStreamsTokensPersistsKvAndHandlesCancelAndPreviewGuard() {
        val root = Files.createTempDirectory("atlas_runtime_coord_test").toFile()
        try {
            var cancelCalled = false
            var resetCalled = false
            var destroyedHandle = 0L
            var lastMessagesJson = ""
            var lastThinkingEffort = ""
            var canceledDuringCall = false

            val fakeRuntime = object : InferenceRuntime {
                override val isNativeLoaded: Boolean = true
                override fun createSession(
                    modelDir: String,
                    maxCtx: Int,
                    expertCacheMb: Int,
                    kvLastFull: Boolean,
                    kvFormat: Int,
                ): Long = 0x1234L

                override fun destroySession(handle: Long) {
                    destroyedHandle = handle
                }

                override fun cancelGeneration(handle: Long) {
                    cancelCalled = (handle == 0x1234L)
                }

                override fun resetConversation(handle: Long) {
                    resetCalled = (handle == 0x1234L)
                }

                override fun generateChatStreaming(
                    handle: Long,
                    messagesJson: String,
                    thinkingEffort: String,
                    maxNewTokens: Int,
                    temperature: Float,
                    kvCkptPath: String,
                    callback: TokenStreamCallback,
                ): String {
                    lastMessagesJson = messagesJson
                    lastThinkingEffort = thinkingEffort
                    if (messagesJson.contains("cancel during call")) {
                        canceledDuringCall = true
                        assertTrue(callback.isCanceled())
                        assertFalse(callback.onDelta("", "late output", 0.0))
                        return """{"finish_reason":"canceled"}"""
                    }
                    callback.onDelta("step1 ", "", 12.5)
                    callback.onDelta("", "Hello", 14.2)
                    callback.onDelta("", " world!", 15.8)
                    return """{"prompt_tokens":18,"reused_kv_tokens":6,"generated_tokens":3,"prefill_ms":40.0,"decode_ms":190.0,"decode_tok_s":15.8,"kv_cursor_pos":20,"kv_last_full":true,"kv_format":"fp8","backend":"vulkan","device":"Adreno 750","finish_reason":"stop","checkpoint_saved":true,"error":""}"""
                }

                override fun getLastError(): String = ""
            }

            // Unloaded / no session stays strictly unready (preview guard)
            val unloadedCoordinator = ChatRuntimeCoordinator(object : InferenceRuntime {
                override val isNativeLoaded: Boolean = false
                override fun createSession(modelDir: String, maxCtx: Int, expertCacheMb: Int, kvLastFull: Boolean, kvFormat: Int): Long = 0L
                override fun destroySession(handle: Long) {}
                override fun cancelGeneration(handle: Long) {}
                override fun resetConversation(handle: Long) {}
                override fun generateChatStreaming(handle: Long, messagesJson: String, thinkingEffort: String, maxNewTokens: Int, temperature: Float, kvCkptPath: String, callback: TokenStreamCallback): String = "{}"
                override fun getLastError(): String = "unloaded"
            })
            assertFalse(unloadedCoordinator.openSession(root).ok)
            assertFalse(unloadedCoordinator.isSessionReady)

            // Active wired session streams deltas, reports tok/s, saves INGCKPT1 cursor, and supports cancel/reset
            val coordinator = ChatRuntimeCoordinator(fakeRuntime)
            val openRes = coordinator.openSession(root)
            assertTrue(openRes.ok)
            assertTrue(coordinator.isSessionReady)

            val streamedReasoning = StringBuilder()
            val streamedContent = StringBuilder()
            val tpsSamples = mutableListOf<Double>()
            val genRes = coordinator.generateChatStreaming(
                messages = listOf("user" to "Hi\nthere"),
                thinkingMode = ThinkingMode.MEDIUM,
                maxNewTokens = 64,
                temperature = 0.0f,
                kvCkptFile = File(root, "conv.ingckpt"),
            ) { r, c, tps ->
                streamedReasoning.append(r)
                streamedContent.append(c)
                tpsSamples.add(tps)
            }

            assertEquals("medium", lastThinkingEffort)
            assertTrue(lastMessagesJson.contains("Hi\\nthere"))
            assertEquals("step1 ", streamedReasoning.toString())
            assertEquals("Hello world!", streamedContent.toString())
            assertEquals(listOf(12.5, 14.2, 15.8), tpsSamples)
            assertEquals(20, genRes.kvCursorPos)
            assertEquals(6, genRes.reusedKvTokens)
            assertTrue(genRes.checkpointSaved)
            assertTrue(genRes.kvLastFull)
            assertEquals("vulkan", genRes.backend)

            val earlyStop = coordinator.generateChatStreaming(
                listOf("user" to "already stopped"), ThinkingMode.OFF, shouldCancel = { true },
            ) { _, _, _ -> error("Canceled request delivered a delta") }
            assertEquals("canceled", earlyStop.finishReason)
            assertFalse(lastMessagesJson.contains("already stopped"))
            val duringCall = coordinator.generateChatStreaming(
                listOf("user" to "cancel during call"), ThinkingMode.OFF, shouldCancel = { canceledDuringCall },
            ) { _, _, _ -> error("Canceled request delivered a delta") }
            assertEquals("canceled", duringCall.finishReason)

            coordinator.cancelGeneration()
            coordinator.resetConversation()
            coordinator.closeSession()
            assertTrue(cancelCalled)
            assertTrue(resetCalled)
            assertEquals(0x1234L, destroyedHandle)
            assertFalse(coordinator.isSessionReady)
            assertTrue((MiniJson.parseObject("""{"k":42}""")["k"] as Number).toInt() == 42)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun shutdownDuringModelLoadReleasesTheUnpublishedSession() {
        val entered = CountDownLatch(1)
        val resume = CountDownLatch(1)
        val releases = mutableListOf<Long>()
        val runtime = object : InferenceRuntime by NativeInferenceRuntime {
            override val isNativeLoaded = true
            override fun createSession(modelDir: String, maxCtx: Int, expertCacheMb: Int, kvLastFull: Boolean, kvFormat: Int): Long {
                entered.countDown()
                check(resume.await(5, TimeUnit.SECONDS))
                return 21L
            }
            override fun createSessionWithOptions(
                modelDir: String,
                maxCtx: Int,
                expertCacheMb: Int,
                kvLastFull: Boolean,
                kvFormat: Int,
                verifiedPackageSha256Hex: String,
                progressCallback: ModelLoadProgressCallback?,
            ): Long = createSession(modelDir, maxCtx, expertCacheMb, kvLastFull, kvFormat)
            override fun destroySession(handle: Long) { releases.add(handle) }
        }
        val coordinator = ChatRuntimeCoordinator(runtime)
        val worker = Executors.newSingleThreadExecutor()
        try {
            val opened = worker.submit<Boolean> { coordinator.openSession(File(".")).ok }
            assertTrue(entered.await(5, TimeUnit.SECONDS))
            coordinator.requestShutdown()
            resume.countDown()
            assertFalse(opened.get(5, TimeUnit.SECONDS))
            coordinator.closeSession()
            assertEquals(listOf(21L), releases)
            assertFalse(coordinator.isSessionReady)
            assertFalse(coordinator.openSession(File(".")).ok)
        } finally {
            resume.countDown()
            worker.shutdownNow()
        }
    }

    @Test
    fun primaryExl3ManifestPinsAllSevenFilesWithEmptyDefaultBaseUrl() {
        val manifest = ModelCatalog.PrimaryExl3Manifest
        assertTrue(manifest.hasPinnedFiles())
        assertEquals(7, manifest.files.size)
        assertEquals(9_630_407_204L, manifest.totalExpectedBytes)
        assertEquals("", manifest.defaultBaseUrl)
        assertEquals("Inkling-2-Mini-atlas-exl3-9g-fp8disk", manifest.directoryName)
        manifest.files.forEach { f ->
            assertTrue("Expected valid pin for ${f.relativePath}", f.hasValidPin())
        }
    }

    @Test
    fun manifestDownloadSupportsMultiFileRangeResumeZeroRequestReuseAndEmptyUrlGuard() {
        val dir = Files.createTempDirectory("atlas_manifest_dl_test").toFile()
        val f1 = """{"model_type":"inkling"}""".toByteArray(Charsets.UTF_8)
        val f2 = "Atlas3DSS-EXL3-Shard-Payload-Data-0123456789".toByteArray(Charsets.UTF_8)
        val filesByPath = mapOf(
            "/pack/config.json" to f1,
            "/pack/shard.safetensors" to f2,
        )
        val serverSocket = ServerSocket(0, 8, InetAddress.getByName("127.0.0.1"))
        val requestPaths = CopyOnWriteArrayList<String>()
        val serverThread = Thread {
            while (!serverSocket.isClosed) {
                runCatching {
                    serverSocket.accept().use { socket ->
                        val reader = BufferedReader(InputStreamReader(socket.getInputStream(), Charsets.US_ASCII))
                        val reqLine = reader.readLine() ?: return@use
                        val path = reqLine.split(" ").getOrElse(1) { "" }
                        var rangeHeader: String? = null
                        while (true) {
                            val line = reader.readLine() ?: break
                            if (line.isEmpty()) break
                            if (line.startsWith("Range:", ignoreCase = true)) {
                                rangeHeader = line.substringAfter(':').trim()
                            }
                        }
                        requestPaths.add(path)
                        val out = socket.getOutputStream()
                        val payload = filesByPath[path]
                        if (payload == null) {
                            out.write("HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".toByteArray(Charsets.US_ASCII))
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
            }
        }.apply {
            isDaemon = true
            start()
        }

        try {
            val manifest = ModelManifestSpec(
                id = "test-manifest",
                displayName = "Test Pack",
                quantSummary = "EXL3",
                directoryName = "test-pack",
                defaultBaseUrl = "",
                files = listOf(
                    PinnedFileSpec("config.json", f1.size.toLong(), sha256Hex(f1)),
                    PinnedFileSpec("shard.safetensors", f2.size.toLong(), sha256Hex(f2)),
                ),
            )
            val modelsDir = File(dir, "models").apply { mkdirs() }
            val mgr = ModelDownloadManager(modelsDir)

            // Empty base URL fails cleanly without misleading "not pinned" message
            assertTrue(mgr.inspectManifestState(manifest) is ModelAvailability.NotDownloaded)
            val emptyErr = mgr.downloadManifestOrResume("", manifest) { }
            assertTrue(emptyErr is ModelAvailability.Error)
            assertFalse((emptyErr as ModelAvailability.Error).message.contains("not pinned", ignoreCase = true))

            // Pre-seed shard .part prefix -> inspect reports PartialResumeAvailable, download resumes via Range
            val packDir = mgr.manifestDir(manifest).apply { mkdirs() }
            File(packDir, "shard.safetensors.part").writeBytes(f2.copyOfRange(0, 12))
            val partial = mgr.inspectManifestState(manifest)
            assertTrue(partial is ModelAvailability.PartialResumeAvailable)
            assertEquals(12L, (partial as ModelAvailability.PartialResumeAvailable).downloadedBytes)

            val baseUrl = "http://127.0.0.1:${serverSocket.localPort}/pack/"
            val ready = mgr.downloadManifestOrResume(baseUrl, manifest) { }
            assertTrue(ready is ModelAvailability.Ready)
            assertEquals((f1.size + f2.size).toLong(), (ready as ModelAvailability.Ready).verifiedBytes)
            assertTrue(ModelSpec.isValidSha256Hex(ready.verifiedSha256Hex))
            assertEquals(f1.toList(), File(packDir, "config.json").readBytes().toList())
            assertEquals(f2.toList(), File(packDir, "shard.safetensors").readBytes().toList())
            assertEquals(2, requestPaths.size)

            // Re-running verify/download makes zero HTTP requests once all manifest files are verified
            val readyAgain = mgr.downloadManifestOrResume("", manifest) { }
            assertTrue(readyAgain is ModelAvailability.Ready)
            assertEquals(2, requestPaths.size)
            assertTrue(mgr.inspectManifestState(manifest, verifyDigests = true) is ModelAvailability.Ready)
        } finally {
            serverSocket.close()
            serverThread.join(1000L)
            dir.deleteRecursively()
        }
    }

    @Test
    fun deviceMemoryBudgetScalesExpertCacheAcrossRamTiers() {
        val mib = 1024L * 1024L
        assertEquals(512, DeviceMemoryBudget.recommendedExpertCacheMb(0L))
        assertEquals(384, DeviceMemoryBudget.recommendedExpertCacheMb(5_500L * mib))   // 6 GB handset
        assertEquals(1024, DeviceMemoryBudget.recommendedExpertCacheMb(7_400L * mib))  // 8 GB handset
        assertEquals(3072, DeviceMemoryBudget.recommendedExpertCacheMb(11_400L * mib)) // 12 GB S24U / S26
        assertEquals(4096, DeviceMemoryBudget.recommendedExpertCacheMb(15_200L * mib)) // 16 GB+ tablet
    }

    @Test
    fun runtimeSessionStoreReusesLoadedSessionAcrossWarmRelaunchAndParsesStageTimings() {
        val dir = Files.createTempDirectory("atlas_warm_relaunch_test").toFile()
        var createCount = 0
        var destroyCount = 0
        val progressSeen = mutableListOf<Triple<String, Long, Long>>()
        val fakeRuntime = object : InferenceRuntime by NativeInferenceRuntime {
            override val isNativeLoaded = true
            override fun createSession(modelDir: String, maxCtx: Int, expertCacheMb: Int, kvLastFull: Boolean, kvFormat: Int): Long {
                createCount += 1
                return 77L
            }
            override fun createSessionWithOptions(
                modelDir: String,
                maxCtx: Int,
                expertCacheMb: Int,
                kvLastFull: Boolean,
                kvFormat: Int,
                verifiedPackageSha256Hex: String,
                progressCallback: ModelLoadProgressCallback?,
            ): Long {
                createCount += 1
                progressCallback?.onProgress("verifying_weights", 3_400_000_000L, 9_600_000_000L)
                progressCallback?.onProgress("init_vulkan", 1L, 1L)
                return 77L
            }
            override fun getSessionPackageSha256(handle: Long): String = "a".repeat(64)
            override fun destroySession(handle: Long) {
                destroyCount += 1
            }
            override fun cancelGeneration(handle: Long) {}
            override fun generateChatStreaming(
                handle: Long,
                messagesJson: String,
                thinkingEffort: String,
                maxNewTokens: Int,
                temperature: Float,
                kvCkptPath: String,
                callback: TokenStreamCallback,
            ): String = """{"prompt_tokens":10,"reused_kv_tokens":0,"generated_tokens":4,"prefill_ms":25.0,"decode_ms":100.0,"decode_tok_s":40.0,"kv_cursor_pos":14,"kv_last_full":true,"kv_format":"fp8","backend":"vulkan","device":"Adreno 750","expert_cache_hits":900,"expert_cache_misses":60,"expert_disk_read_bytes":72000000,"stage_embed_ms":1.1,"stage_dense_ms":12.3,"stage_attn_ms":4.5,"stage_moe_fetch_ms":8.2,"stage_moe_upload_ms":3.4,"stage_moe_gpu_ms":55.6,"stage_unembed_ms":11.7,"stage_misc_ms":3.2,"decode_stage_embed_ms":0.4,"decode_stage_dense_ms":6.1,"decode_stage_attn_ms":2.2,"decode_stage_moe_fetch_ms":1.5,"decode_stage_moe_upload_ms":1.1,"decode_stage_moe_gpu_ms":22.0,"decode_stage_unembed_ms":5.0,"decode_stage_misc_ms":1.2,"decode_expert_cache_hits":300,"decode_expert_cache_misses":12,"decode_expert_disk_read_bytes":14400000,"finish_reason":"stop","checkpoint_saved":true,"error":""}"""
        }

        try {
            RuntimeSessionStore.installForTest(ChatRuntimeCoordinator(fakeRuntime))
            val c1 = RuntimeSessionStore.getOrCreate()
            val open1 = c1.openSession(dir, expertCacheMb = 3072) { stage, done, total ->
                progressSeen += Triple(stage, done, total)
            }
            assertTrue(open1.ok)
            assertEquals("a".repeat(64), open1.packageSha256Hex)
            assertEquals(2, progressSeen.size)
            assertEquals("verifying_weights", progressSeen[0].first)
            assertEquals(1, createCount)

            // Simulate Back press -> cancelGeneration only, session remains resident in process store
            c1.cancelGeneration()
            val c2 = RuntimeSessionStore.getOrCreate()
            assertTrue(c2 === c1)
            assertTrue(c2.isSessionReady)
            assertTrue(c2.openSession(dir, expertCacheMb = 3072).ok)
            assertEquals(1, createCount)
            assertEquals(0, destroyCount)

            val gen = c2.generateChatStreaming(listOf("user" to "hi"), ThinkingMode.OFF) { _, _, _ -> }
            assertEquals(900L, gen.expertCacheHits)
            assertEquals(60L, gen.expertCacheMisses)
            assertEquals(72_000_000L, gen.expertDiskReadBytes)
            assertEquals(55.6, gen.stageMoeGpuMs, 1e-6)
            assertEquals(11.7, gen.stageUnembedMs, 1e-6)
            assertEquals(22.0, gen.decodeStageMoeGpuMs, 1e-6)
            assertEquals(300L, gen.decodeExpertCacheHits)
            assertEquals(12L, gen.decodeExpertCacheMisses)
            assertEquals(14_400_000L, gen.decodeExpertDiskReadBytes)

            RuntimeSessionStore.clearForShutdown()
            assertEquals(1, destroyCount)
        } finally {
            RuntimeSessionStore.clearForShutdown()
            dir.deleteRecursively()
        }
    }

    @Test
    fun verifiedPackageReceiptRequiresKernelFsVerityImmutabilityAndInvalidatesOnChange() {
        val root = Files.createTempDirectory("atlas_fsverity_receipt_test").toFile()
        try {
            val privateRoot = File(root, "app_files").apply { mkdirs() }
            val modelDir = File(privateRoot, "models/inkling").apply { mkdirs() }
            val externalDir = File(root, "external_models/inkling").apply { mkdirs() }
            val receiptFile = File(privateRoot, "verified_package_receipt_v2.json")

            val probes = mutableMapOf<String, FsVerityFileProbe>()
            VerifiedPackageReceiptStore.PINNED_FILES.forEachIndexed { idx, name ->
                File(modelDir, name).writeText("payload-$idx")
                File(externalDir, name).writeText("payload-$idx")
                val hex = "%064x".format(idx + 1)
                probes[name] = FsVerityFileProbe(
                    supported = true,
                    verified = true,
                    immutable = true,
                    dev = 42L,
                    ino = 1000L + idx,
                    size = 100L + idx,
                    fsVeritySha256Hex = hex,
                )
            }

            val store = VerifiedPackageReceiptStore(
                receiptFile = receiptFile,
                measureFsVerity = { f -> probes[f.name] ?: FsVerityFileProbe(error = "missing") },
                enableAndMeasureFsVerity = { f -> probes[f.name] ?: FsVerityFileProbe(error = "missing") },
            )
            val pkgSha = "b".repeat(64)

            // Refuses external storage outside app-private root
            assertFalse(store.sealAndWriteReceipt(externalDir, privateRoot, 1L, 5000L, pkgSha).sealed)

            // Seals cleanly when all 7 files have kernel fs-verity + immutability
            assertTrue(store.sealAndWriteReceipt(modelDir, privateRoot, 1L, 5000L, pkgSha).sealed)
            assertEquals(pkgSha, store.readVerifiedPackageSha256(modelDir, privateRoot, 1L, 5000L))

            // App update/restore invalidates receipt
            assertNull(store.readVerifiedPackageSha256(modelDir, privateRoot, 1L, 5001L))
            assertFalse(receiptFile.exists())

            // Re-seal, then simulate file replacement (inode change) -> invalidates and falls back to null
            assertTrue(store.sealAndWriteReceipt(modelDir, privateRoot, 1L, 5000L, pkgSha).sealed)
            val orig = probes["model-00001-of-00002.safetensors"]!!
            probes["model-00001-of-00002.safetensors"] = orig.copy(ino = orig.ino + 99L)
            assertNull(store.readVerifiedPackageSha256(modelDir, privateRoot, 1L, 5000L))

            // Simulate non-immutable or unsupported fs-verity -> refuses to seal and returns null
            probes["model-00001-of-00002.safetensors"] = orig.copy(immutable = false)
            assertFalse(store.sealAndWriteReceipt(modelDir, privateRoot, 1L, 5000L, pkgSha).sealed)
            probes["model-00001-of-00002.safetensors"] = orig.copy(supported = false, verified = false, immutable = false)
            assertFalse(store.sealAndWriteReceipt(modelDir, privateRoot, 1L, 5000L, pkgSha).sealed)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun webSearchToolParsesWikipediaAndNewsRssOverLocalHttpAndEncodesNativeToolWireMessages() {
        val wikiPayload = """
            {"query":{"pages":{"79597307":{"pageid":79597307,"title":"2025 World Series","index":1,"extract":"The 2025 World Series was won by the Los Angeles Dodgers over the Toronto Blue Jays in seven games."}}}}
        """.trimIndent().toByteArray(Charsets.UTF_8)
        val rssPayload = """
            <?xml version="1.0" encoding="UTF-8"?><rss><channel><item><title>Dodgers win 2025 World Series in Game 7</title><link>https://example.org/ws</link><pubDate>Sun, 02 Nov 2025 04:00:00 GMT</pubDate><source>MLB</source></item></channel></rss>
        """.trimIndent().toByteArray(Charsets.UTF_8)

        val wikiServer = startHttpServer(wikiPayload)
        val rssServer = startHttpServer(rssPayload)
        try {
            val tool = WebSearchTool(
                wikipediaApiBase = "http://127.0.0.1:${wikiServer.port}/w/api.php",
                newsRssBase = "http://127.0.0.1:${rssServer.port}/rss/search",
            )
            assertEquals("2025 World Series winner", WebSearchTool.extractQueryFromArguments("""{"query":"2025 World Series winner"}"""))
            val res = tool.search("2025 World Series winner")
            assertTrue(res.ok)
            assertEquals(2, res.items.size)
            assertTrue(res.formattedForModel.contains("Los Angeles Dodgers"))
            assertTrue(res.formattedForModel.contains("Toronto Blue Jays"))
            assertTrue(res.formattedForModel.contains("Dodgers win 2025 World Series"))
            assertTrue(WebSearchTool.buildSystemPrompt("2026-11-26").contains("2026-11-26"))
            assertTrue(WebSearchTool.TOOLS_SCHEMA_JSON.contains("\"name\":\"web_search\""))

            val wireJson = MiniJson.encodeChatMessagesJson(
                listOf(
                    ChatWireMessage(role = "system", content = WebSearchTool.buildSystemPrompt("2026-11-26")),
                    ChatWireMessage(role = "user", content = "who won the world series last year"),
                    ChatWireMessage(
                        role = "assistant",
                        toolCalls = listOf(NativeToolCall("call_1", "web_search", """{"query":"2025 World Series winner"}""")),
                    ),
                    ChatWireMessage(role = "tool", name = "web_search", toolCallId = "call_1", content = res.formattedForModel),
                )
            )
            assertTrue(wireJson.contains("\"tool_calls\""))
            assertTrue(wireJson.contains("\"tool_call_id\":\"call_1\""))
            assertTrue(wireJson.contains("\"name\":\"web_search\""))
        } finally {
            wikiServer.close()
            rssServer.close()
        }
    }

    @Test
    fun chatRuntimeCoordinatorParsesNativeToolCallsAndForwardsToolsSchema() {
        val dir = Files.createTempDirectory("atlas_toolcall_coord_test").toFile()
        var capturedToolsJson = ""
        var capturedMessagesJson = ""
        val fakeRuntime = object : InferenceRuntime {
            override val isNativeLoaded = true
            override fun createSession(modelDir: String, maxCtx: Int, expertCacheMb: Int, kvLastFull: Boolean, kvFormat: Int) = 7L
            override fun destroySession(handle: Long) {}
            override fun cancelGeneration(handle: Long) {}
            override fun resetConversation(handle: Long) {}
            override fun generateChatStreaming(
                handle: Long,
                messagesJson: String,
                thinkingEffort: String,
                maxNewTokens: Int,
                temperature: Float,
                kvCkptPath: String,
                callback: TokenStreamCallback,
            ) = """{"generated_tokens":0,"finish_reason":"stop","error":""}"""

            override fun generateChatStreamingWithTools(
                handle: Long,
                messagesJson: String,
                toolsJson: String,
                thinkingEffort: String,
                maxNewTokens: Int,
                temperature: Float,
                kvCkptPath: String,
                callback: TokenStreamCallback,
            ): String {
                capturedMessagesJson = messagesJson
                capturedToolsJson = toolsJson
                return """{"prompt_tokens":95,"reused_kv_tokens":0,"generated_tokens":18,"decode_tok_s":4.1,"finish_reason":"tool_calls","tool_calls":[{"id":"call_abc","name":"web_search","arguments":"{\"query\":\"2025 World Series winner\"}"}],"checkpoint_saved":true,"error":""}"""
            }

            override fun getLastError() = ""
        }
        try {
            val coord = ChatRuntimeCoordinator(fakeRuntime)
            assertTrue(coord.openSession(dir).ok)
            val res = coord.generateChatStreamingWithTools(
                messages = listOf(
                    ChatWireMessage(role = "system", content = WebSearchTool.buildSystemPrompt("2026-11-26")),
                    ChatWireMessage(role = "user", content = "who won the world series last year"),
                ),
                toolsJson = WebSearchTool.TOOLS_SCHEMA_JSON,
                thinkingMode = ThinkingMode.OFF,
            ) { _, _, _ -> }
            assertEquals("tool_calls", res.finishReason)
            assertEquals(1, res.toolCalls.size)
            assertEquals("call_abc", res.toolCalls[0].id)
            assertEquals("web_search", res.toolCalls[0].name)
            assertEquals("2025 World Series winner", WebSearchTool.extractQueryFromArguments(res.toolCalls[0].argumentsJson))
            assertTrue(capturedToolsJson.contains("\"web_search\""))
            assertTrue(capturedMessagesJson.contains("who won the world series last year"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun homeBrainClientEnforcesLocalLanOnlyAndParsesStreamingSseAndReasoningEffortOff() {
        val client = HomeBrainClient(connectTimeoutMs = 2_000, readTimeoutMs = 5_000)
        assertTrue(client.isLocalLanUrl("http://192.168.86.28:8080"))
        assertTrue(client.isLocalLanUrl("10.0.0.5:8080"))
        assertTrue(client.isLocalLanUrl("http://127.0.0.1:8080"))
        assertTrue(client.isLocalLanUrl("http://homebrain.local:8080"))
        assertFalse(client.isLocalLanUrl("https://api.openai.com"))
        assertFalse(client.isLocalLanUrl("https://atlas3d.example.com"))
        assertFalse(client.isLocalLanUrl(""))

        val capturedBody = StringBuilder()
        val server = ServerSocket(0, 4, InetAddress.getByName("127.0.0.1"))
        val t = Thread {
            while (!server.isClosed) {
                runCatching {
                    server.accept().use { sock ->
                        val reader = BufferedReader(InputStreamReader(sock.getInputStream(), Charsets.UTF_8))
                        val reqLine = reader.readLine() ?: return@use
                        var contentLen = 0
                        while (true) {
                            val h = reader.readLine() ?: break
                            if (h.isEmpty()) break
                            if (h.startsWith("Content-Length:", ignoreCase = true)) {
                                contentLen = h.substringAfter(':').trim().toIntOrNull() ?: 0
                            }
                        }
                        if (contentLen > 0) {
                            val buf = CharArray(contentLen)
                            var r = 0
                            while (r < contentLen) {
                                val n = reader.read(buf, r, contentLen - r)
                                if (n <= 0) break
                                r += n
                            }
                            capturedBody.append(buf, 0, r)
                        }
                        val out = sock.getOutputStream()
                        if (reqLine.startsWith("GET /health")) {
                            val body = """{"status":"ok","model":"inkling-2-mini"}"""
                            out.write("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.length}\r\nConnection: close\r\n\r\n$body".toByteArray(Charsets.UTF_8))
                        } else {
                            val sse = buildString {
                                append("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"check \"}}]}\n\n")
                                append("data: {\"choices\":[{\"delta\":{\"content\":\"19/77\"}}]}\n\n")
                                append("data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":52,\"completion_tokens\":5,\"prompt_tokens_details\":{\"cached_tokens\":30}}}\n\n")
                                append("data: [DONE]\n\n")
                            }
                            out.write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: ${sse.toByteArray().size}\r\nConnection: close\r\n\r\n$sse".toByteArray(Charsets.UTF_8))
                        }
                        out.flush()
                    }
                }
            }
        }.apply { isDaemon = true; start() }
        try {
            val base = "http://127.0.0.1:${server.localPort}"
            val health = client.checkHealth(base)
            assertTrue(health.reachable)
            assertEquals("inkling-2-mini", health.modelId)

            val streamed = StringBuilder()
            val res = client.streamChat(
                rawBaseUrl = base,
                messages = listOf(ChatWireMessage(role = "user", content = "Compute 19/77")),
                thinkingMode = ThinkingMode.OFF,
                modelIdHint = "inkling-2-mini",
            ) { _, c, _ -> streamed.append(c) }
            assertTrue(res.ok)
            assertEquals("19/77", res.content)
            assertEquals("19/77", streamed.toString())
            assertEquals("check ", res.reasoning)
            assertEquals(30, res.cachedPromptTokens)
            assertTrue(res.firstTokenTtftMs >= 0.0)
            assertTrue(capturedBody.toString().contains("\"reasoning_effort\":\"none\""))
            assertTrue(capturedBody.toString().contains("\"enable_thinking\":false"))
        } finally {
            server.close()
            t.join(1000L)
        }
    }

    @Test
    fun tinyArrayToolsAndFastTalkerCoordinatorParseEscalationAndPersistConfig() {
        val dir = Files.createTempDirectory("atlas_tiny_array_test").toFile()
        try {
            val schema = TinyArrayTools.buildToolsSchemaJson(
                webSearchEnabled = true,
                inklingAvailable = true,
                homeBrainAvailable = true,
            )
            assertTrue(schema.contains(TinyArrayTools.TOOL_WEB_SEARCH))
            assertTrue(schema.contains(TinyArrayTools.TOOL_ESCALATE_INKLING))
            assertTrue(schema.contains(TinyArrayTools.TOOL_ESCALATE_HOME_BRAIN))
            assertEquals(
                "needs deep math proof",
                TinyArrayTools.extractReasonFromArguments("""{"reason":"needs deep math proof"}"""),
            )

            val cfgStore = HomeBrainConfigStore(File(dir, "hb.json"))
            cfgStore.save(HomeBrainConfig(baseUrl = "http://192.168.86.28:8080", routingMode = ArrayRoutingMode.AUTO))
            val loaded = cfgStore.load()
            assertEquals("http://192.168.86.28:8080", loaded.baseUrl)
            assertEquals(ArrayRoutingMode.AUTO, loaded.routingMode)

            val fakeFt = object : FastTalkerRuntime {
                override val isNativeLoaded = true
                override fun loadModel(ggufPath: String, maxCtx: Int, nThreads: Int) = 11L
                override fun destroyModel(handle: Long) {}
                override fun cancel(handle: Long) {}
                override fun resetKv(handle: Long) {}
                override fun generateChatStreamingWithTools(
                    handle: Long,
                    messagesJson: String,
                    toolsJson: String,
                    enableThinking: Boolean,
                    reasoningBudgetTokens: Int,
                    maxNewTokens: Int,
                    temperature: Float,
                    callback: TokenStreamCallback,
                ) = """{"prompt_tokens":80,"reused_kv_tokens":0,"generated_tokens":14,"decode_tok_s":63.2,"finish_reason":"tool_calls","tool_calls":[{"id":"ft_1","name":"escalate_to_inkling","arguments":"{\"reason\":\"complex derivation\"}"}],"error":""}"""
                override fun getLastError() = ""
            }
            val coord = FastTalkerCoordinator(fakeFt)
            val modelFile = File(dir, "fake.gguf").apply { writeText("gguf") }
            assertTrue(coord.open(modelFile, "Qwen3.5-0.8B").ok)
            val res = coord.generateChatStreamingWithTools(
                messages = listOf(ChatWireMessage(role = "user", content = "prove Fermat")),
                toolsJson = schema,
                enableThinking = true,
                reasoningBudgetTokens = 80,
            ) { _, _, _ -> }
            assertEquals(63.2, res.decodeTokPerSec, 1e-6)
            assertEquals(1, res.toolCalls.size)
            assertEquals("escalate_to_inkling", res.toolCalls[0].name)
        } finally {
            dir.deleteRecursively()
        }
    }
}
