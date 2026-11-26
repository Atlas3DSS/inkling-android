package com.atlas3d.inkling.mobile.ui

import android.app.Activity
import android.app.ActivityManager
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.util.Log
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.atlas3d.inkling.mobile.BuildConfig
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
import com.atlas3d.inkling.mobile.data.ThinkingMode
import com.atlas3d.inkling.mobile.data.VerifiedPackageReceiptStore
import kotlin.math.roundToInt
import com.atlas3d.inkling.mobile.monetization.MonetizationProvider
import com.atlas3d.inkling.mobile.runtime.ChatRuntimeCoordinator
import com.atlas3d.inkling.mobile.runtime.ChatWireMessage
import com.atlas3d.inkling.mobile.runtime.DeviceMemoryBudget
import com.atlas3d.inkling.mobile.runtime.InklingNativeBridge
import com.atlas3d.inkling.mobile.runtime.NativeGenerateResult
import com.atlas3d.inkling.mobile.runtime.RuntimeSessionStore
import com.atlas3d.inkling.mobile.runtime.WebSearchTool
import com.atlas3d.inkling.mobile.service.InklingInferenceService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import java.io.FileOutputStream
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

data class MainUiState(
    val modelAvailability: ModelAvailability = ModelAvailability.NotDownloaded,
    val showOnboarding: Boolean = true,
    val isPreviewShellMode: Boolean = true,
    val isInferenceWired: Boolean = false,
    val isModelLoading: Boolean = false,
    val loadStageLabel: String = "",
    val loadProgressFraction: Float = 0f,
    val modelLoadError: String? = null,
    val downloadUrlInput: String = ModelCatalog.PrimaryExl3Manifest.defaultBaseUrl,
    val conversations: List<ConversationRecord> = emptyList(),
    val activeConversationId: String = "",
    val composerText: String = "",
    val pendingAttachmentUri: String? = null,
    val webSearchEnabled: Boolean = true,
    val isGenerating: Boolean = false,
    val liveTokensPerSec: Double? = null,
    val hardwareSummary: String = "Preview Shell · Engine Pending",
) {
    val activeConversation: ConversationRecord?
        get() = conversations.firstOrNull { it.id == activeConversationId } ?: conversations.firstOrNull()

    val thinkingMode: ThinkingMode
        get() = activeConversation?.thinkingMode ?: ThinkingMode.LOW

    val isModelVerifiedReady: Boolean
        get() = modelAvailability is ModelAvailability.Ready
}

class MainViewModel(
    private val appContext: Context,
    val monetizationProvider: MonetizationProvider,
) : ViewModel() {

    private val modelsDir = File(appContext.filesDir, "models")
    private val attachDir = File(appContext.filesDir, "attachments")
    private val ckptDir = File(appContext.filesDir, "kv_ckpts")
    private val store = ConversationStore(File(appContext.filesDir, "conversations_v1.json"))
    private val receiptStore = VerifiedPackageReceiptStore(
        receiptFile = File(appContext.filesDir, "verified_package_receipt_v2.json"),
        measureFsVerity = { f -> VerifiedPackageReceiptStore.parseProbeJson(InklingNativeBridge.measureFsVerityJson(f.absolutePath)) },
        enableAndMeasureFsVerity = { f -> VerifiedPackageReceiptStore.parseProbeJson(InklingNativeBridge.enableAndMeasureFsVerityJson(f.absolutePath)) },
    )
    private val checkpointDetector = LocalCheckpointDetector()
    private val runtimeCoordinator: ChatRuntimeCoordinator = RuntimeSessionStore.getOrCreate()
    private val webSearchTool = WebSearchTool()
    private val downloadManager = ModelDownloadManager(
        modelsDir = modelsDir,
        spec = ModelCatalog.PrimaryModel,
        sha256HexProvider = { f ->
            InklingNativeBridge.sha256FileHex(f.absolutePath)
                ?: ModelDownloadManager.computeSha256Java(f)
        },
    )

    private val _uiState = MutableStateFlow(MainUiState())
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    private var downloadJob: Job? = null
    private var generationJob: Job? = null
    private val cancelRequested = AtomicBoolean()

    init {
        monetizationProvider.initialize()
        loadInitialState()
    }

    private fun candidateCheckpointRoots(): List<File> {
        val roots = mutableListOf(modelsDir)
        appContext.getExternalFilesDir(null)?.let { extRoot ->
            roots.add(File(extRoot, "models"))
        }
        return roots
    }

    private fun resolveExpertCacheMb(): Int {
        val am = appContext.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val info = ActivityManager.MemoryInfo()
        val totalBytes = if (am != null) {
            am.getMemoryInfo(info)
            info.totalMem
        } else {
            0L
        }
        return DeviceMemoryBudget.recommendedExpertCacheMb(totalBytes)
    }

    private fun loadInitialState() {
        val snap = store.load()
        val cachedReady = RuntimeSessionStore.cachedVerifiedReady
        if (runtimeCoordinator.isSessionReady && cachedReady != null) {
            _uiState.update {
                it.copy(
                    modelAvailability = cachedReady,
                    showOnboarding = false,
                    isPreviewShellMode = false,
                    isInferenceWired = true,
                    isModelLoading = false,
                    modelLoadError = null,
                    hardwareSummary = RuntimeSessionStore.cachedHardwareSummary ?: it.hardwareSummary,
                    conversations = snap.conversations,
                    activeConversationId = snap.activeConversationId,
                )
            }
            return
        }

        val initialModelState = downloadManager.inspectManifestState(
            manifest = ModelCatalog.PrimaryExl3Manifest,
            verifyDigests = false,
        )
        val allFilesExactSizePresent =
            initialModelState is ModelAvailability.PartialResumeAvailable &&
                initialModelState.expectedBytes > 0L &&
                initialModelState.downloadedBytes == initialModelState.expectedBytes
        val displayAvailability = if (allFilesExactSizePresent) ModelAvailability.Verifying else initialModelState

        _uiState.update {
            it.copy(
                modelAvailability = displayAvailability,
                showOnboarding = displayAvailability !is ModelAvailability.Ready,
                isPreviewShellMode = true,
                isInferenceWired = false,
                isModelLoading = allFilesExactSizePresent,
                modelLoadError = null,
                hardwareSummary = if (allFilesExactSizePresent) "Loading local checkpoint..." else it.hardwareSummary,
                conversations = snap.conversations,
                activeConversationId = snap.activeConversationId,
            )
        }

        inspectAndWireLocalRuntimeAsync()
    }

    private fun resolveInstallGeneration(): Pair<Long, Long> {
        return runCatching {
            val pi = appContext.packageManager.getPackageInfo(appContext.packageName, 0)
            pi.longVersionCode to pi.lastUpdateTime
        }.getOrElse {
            BuildConfig.VERSION_CODE.toLong() to 0L
        }
    }

    private fun formatDecimalGb(bytes: Long): String =
        String.format("%.1f GB", bytes.toDouble() / 1_000_000_000.0)

    private fun inspectAndWireLocalRuntimeAsync(forceFullReverify: Boolean = false) {
        viewModelScope.launch(Dispatchers.IO) {
            val cachedReady = RuntimeSessionStore.cachedVerifiedReady
            if (!forceFullReverify && runtimeCoordinator.isSessionReady && cachedReady != null) {
                _uiState.update {
                    it.copy(
                        modelAvailability = cachedReady,
                        showOnboarding = false,
                        isPreviewShellMode = false,
                        isInferenceWired = true,
                        isModelLoading = false,
                        loadStageLabel = "",
                        loadProgressFraction = 1f,
                        modelLoadError = null,
                        hardwareSummary = RuntimeSessionStore.cachedHardwareSummary ?: it.hardwareSummary,
                    )
                }
                return@launch
            }

            val probeJson = InklingNativeBridge.probeDeviceJson(appContext.cacheDir.absolutePath)
            val backendLabel = when {
                probeJson.contains("Adreno", ignoreCase = true) -> "Adreno Vulkan"
                probeJson.contains("vulkan", ignoreCase = true) -> "Vulkan"
                else -> "CPU"
            }
            val expertCacheMb = resolveExpertCacheMb()

            when (val localScan = checkpointDetector.scan(candidateCheckpointRoots())) {
                is LocalCheckpointResult.Verified -> {
                    val (appVerCode, appUpdateMs) = resolveInstallGeneration()
                    if (forceFullReverify) {
                        receiptStore.clear()
                    }
                    val tReceipt0 = System.nanoTime()
                    val fastReceiptPkgSha = if (forceFullReverify) {
                        null
                    } else {
                        receiptStore.readVerifiedPackageSha256(
                            modelDir = localScan.modelDir,
                            allowedPrivateRoot = appContext.filesDir,
                            appVersionCode = appVerCode,
                            appLastUpdateTimeMs = appUpdateMs,
                        )
                    }
                    val receiptCheckMs = (System.nanoTime() - tReceipt0) / 1_000_000.0
                    val usedFastReceipt = fastReceiptPkgSha != null
                    Log.i(
                        "InklingReceipt",
                        "receipt_check fast_hit=$usedFastReceipt force_reverify=$forceFullReverify check_ms=${"%.2f".format(receiptCheckMs)} model_dir=${localScan.modelDir.name}",
                    )

                    _uiState.update {
                        it.copy(
                            modelAvailability = ModelAvailability.Verifying,
                            isModelLoading = true,
                            loadStageLabel = if (usedFastReceipt) {
                                "Verified (fs-verity) · Loading $backendLabel weights..."
                            } else {
                                "Loading $backendLabel weights (0%)..."
                            },
                            loadProgressFraction = 0.03f,
                            modelLoadError = null,
                            hardwareSummary = if (usedFastReceipt) {
                                "$backendLabel (${expertCacheMb} MiB cache) · Kernel fs-verity receipt"
                            } else {
                                "$backendLabel (${expertCacheMb} MiB cache) · Full SHA-256 verification"
                            },
                        )
                    }
                    val tOpen0 = System.nanoTime()
                    val sessionRes = runtimeCoordinator.openSession(
                        modelDir = localScan.modelDir,
                        maxCtx = 2048,
                        expertCacheMb = expertCacheMb,
                        kvLastFull = true,
                        kvFormat = 1,
                        verifiedPackageSha256Hex = fastReceiptPkgSha.orEmpty(),
                        onLoadProgress = { stage, doneBytes, totalBytes ->
                            val rawFrac = if (totalBytes > 0L) {
                                (doneBytes.toFloat() / totalBytes.toFloat()).coerceIn(0f, 1f)
                            } else 0f
                            val (uiFrac, label) = when (stage) {
                                "loading_weights" -> {
                                    val mapped = if (usedFastReceipt) {
                                        0.04f + rawFrac * 0.90f
                                    } else {
                                        0.04f + rawFrac * 0.16f
                                    }
                                    val pct = (rawFrac * 100f).roundToInt()
                                    mapped to "Loading weights: ${formatDecimalGb(doneBytes)} / ${formatDecimalGb(totalBytes)} ($pct%)"
                                }
                                "verifying_weights" -> {
                                    val mapped = 0.20f + rawFrac * 0.75f
                                    val pct = (rawFrac * 100f).roundToInt()
                                    mapped to "Verifying weights: ${formatDecimalGb(doneBytes)} / ${formatDecimalGb(totalBytes)} ($pct%)"
                                }
                                "init_vulkan" -> 0.96f to "Initializing $backendLabel shaders..."
                                else -> 0.50f to "Preparing $backendLabel runtime..."
                            }
                            _uiState.update { st ->
                                st.copy(
                                    loadStageLabel = label,
                                    loadProgressFraction = uiFrac.coerceIn(0.03f, 0.99f),
                                )
                            }
                        },
                    )
                    val openMs = (System.nanoTime() - tOpen0) / 1_000_000.0
                    if (sessionRes.ok) {
                        if (!usedFastReceipt && sessionRes.packageSha256Hex.length == 64) {
                            _uiState.update { st ->
                                st.copy(
                                    loadStageLabel = "Sealing kernel integrity (fs-verity)...",
                                    loadProgressFraction = 0.98f,
                                )
                            }
                            val sealRes = receiptStore.sealAndWriteReceipt(
                                modelDir = localScan.modelDir,
                                allowedPrivateRoot = appContext.filesDir,
                                appVersionCode = appVerCode,
                                appLastUpdateTimeMs = appUpdateMs,
                                packageSha256Hex = sessionRes.packageSha256Hex,
                            )
                            Log.i("InklingReceipt", "receipt_seal sealed=${sealRes.sealed} reason=${sealRes.reason}")
                        }
                        Log.i(
                            "InklingReceipt",
                            "cold_load_complete fast_receipt=$usedFastReceipt open_ms=${"%.1f".format(openMs)} pkg_sha=${sessionRes.packageSha256Hex.take(12)}",
                        )
                        val ready = ModelAvailability.Ready(
                            modelFile = localScan.modelDir,
                            verifiedBytes = localScan.totalWeightBytes,
                            verifiedSha256Hex = localScan.fingerprintSha256Hex,
                        )
                        val summary = "$backendLabel · ${localScan.exl3Layers}L EXL3 · ${expertCacheMb}M LRU · 4-Slot KV"
                        RuntimeSessionStore.cachedVerifiedReady = ready
                        RuntimeSessionStore.cachedHardwareSummary = summary
                        _uiState.update {
                            it.copy(
                                modelAvailability = ready,
                                showOnboarding = false,
                                isPreviewShellMode = false,
                                isInferenceWired = true,
                                isModelLoading = false,
                                loadStageLabel = "",
                                loadProgressFraction = 1f,
                                modelLoadError = null,
                                hardwareSummary = summary,
                            )
                        }
                    } else {
                        runtimeCoordinator.closeSession()
                        RuntimeSessionStore.cachedVerifiedReady = null
                        RuntimeSessionStore.cachedHardwareSummary = null
                        _uiState.update {
                            it.copy(
                                modelAvailability = ModelAvailability.Error(
                                    message = "Failed to load Inkling-2-Mini on $backendLabel: ${sessionRes.error}",
                                    downloadedBytes = localScan.totalWeightBytes,
                                    expectedBytes = ModelCatalog.PrimaryExl3Manifest.totalExpectedBytes,
                                ),
                                isInferenceWired = false,
                                isPreviewShellMode = true,
                                isModelLoading = false,
                                loadStageLabel = "",
                                loadProgressFraction = 0f,
                                modelLoadError = sessionRes.error,
                                hardwareSummary = "$backendLabel · Load Failed (${sessionRes.error.take(48)})",
                            )
                        }
                    }
                }
                is LocalCheckpointResult.Rejected -> {
                    runtimeCoordinator.closeSession()
                    RuntimeSessionStore.cachedVerifiedReady = null
                    RuntimeSessionStore.cachedHardwareSummary = null
                    val dlState = downloadManager.inspectManifestState(
                        manifest = ModelCatalog.PrimaryExl3Manifest,
                        verifyDigests = false,
                    )
                    val effState = if (dlState is ModelAvailability.NotDownloaded) {
                        ModelAvailability.Error(
                            message = localScan.reason,
                            downloadedBytes = 0L,
                            expectedBytes = ModelCatalog.PrimaryExl3Manifest.totalExpectedBytes,
                        )
                    } else {
                        dlState
                    }
                    _uiState.update {
                        it.copy(
                            modelAvailability = effState,
                            isInferenceWired = false,
                            isPreviewShellMode = true,
                            isModelLoading = false,
                            modelLoadError = localScan.reason,
                            hardwareSummary = "$backendLabel Probe OK · Checkpoint Unverified",
                        )
                    }
                }
                LocalCheckpointResult.NoneFound -> {
                    runtimeCoordinator.closeSession()
                    RuntimeSessionStore.cachedVerifiedReady = null
                    RuntimeSessionStore.cachedHardwareSummary = null
                    val previewSummary = when {
                        probeJson.contains("Adreno", ignoreCase = true) -> "Adreno Probe OK · Inference Pending"
                        probeJson.contains("vulkan", ignoreCase = true) -> "Vulkan Probe OK · Inference Pending"
                        else -> "Preview Shell · Engine Pending"
                    }
                    _uiState.update {
                        it.copy(
                            isInferenceWired = false,
                            isPreviewShellMode = true,
                            isModelLoading = false,
                            modelLoadError = null,
                            hardwareSummary = previewSummary,
                        )
                    }
                }
            }
        }
    }

    fun onHostResumed() {
        monetizationProvider.onHostResumed()
    }

    fun updateDownloadUrl(url: String) {
        _uiState.update { it.copy(downloadUrlInput = url) }
    }

    fun startOrResumeModelDownload() {
        if (downloadJob?.isActive == true) return
        val existingState = _uiState.value.modelAvailability
        if (existingState is ModelAvailability.Ready && runtimeCoordinator.isSessionReady) {
            _uiState.update {
                it.copy(
                    modelAvailability = existingState,
                    showOnboarding = false,
                    isPreviewShellMode = false,
                    isInferenceWired = true,
                )
            }
            return
        }
        val baseUrl = _uiState.value.downloadUrlInput.trim()
        InklingInferenceService.updateStatus(appContext, "Checking Atlas Inkling 7-file EXL3 checkpoint...")
        downloadJob = viewModelScope.launch(Dispatchers.IO) {
            val finalState = downloadManager.downloadManifestOrResume(
                baseUrl = baseUrl,
                manifest = ModelCatalog.PrimaryExl3Manifest,
            ) { progress ->
                _uiState.update { it.copy(modelAvailability = progress) }
            }
            _uiState.update { current ->
                val keepLive = runtimeCoordinator.isSessionReady && finalState is ModelAvailability.Ready
                current.copy(
                    modelAvailability = finalState,
                    showOnboarding = finalState !is ModelAvailability.Ready,
                    isPreviewShellMode = !keepLive,
                    isInferenceWired = keepLive,
                )
            }
            InklingInferenceService.stop(appContext)
            if (finalState is ModelAvailability.Ready) {
                inspectAndWireLocalRuntimeAsync()
            }
        }
    }

    fun pauseDownload() {
        downloadManager.requestCancel()
        InklingInferenceService.stop(appContext)
    }

    fun refreshLocalModelCheck() {
        receiptStore.clear()
        RuntimeSessionStore.cachedVerifiedReady = null
        RuntimeSessionStore.cachedHardwareSummary = null
        runtimeCoordinator.closeSession()
        _uiState.update { current ->
            current.copy(
                modelAvailability = ModelAvailability.Verifying,
                isPreviewShellMode = true,
                isInferenceWired = false,
                isModelLoading = true,
                loadStageLabel = "Starting full SHA-256 verification...",
                loadProgressFraction = 0.02f,
                modelLoadError = null,
            )
        }
        inspectAndWireLocalRuntimeAsync(forceFullReverify = true)
    }

    /**
     * Returns to chat. If a verified local checkpoint and native session are already active,
     * preserves [ModelAvailability.Ready] and live inference state; otherwise enters honest UI Preview.
     */
    fun enterOfflineChatPreview() {
        _uiState.update { current ->
            val hasLiveReady = current.modelAvailability is ModelAvailability.Ready && runtimeCoordinator.isSessionReady
            if (hasLiveReady) {
                current.copy(
                    isPreviewShellMode = false,
                    isInferenceWired = true,
                    showOnboarding = false,
                )
            } else {
                val manifestState = downloadManager.inspectManifestState(
                    manifest = ModelCatalog.PrimaryExl3Manifest,
                    verifyDigests = false,
                )
                current.copy(
                    modelAvailability = manifestState,
                    isPreviewShellMode = true,
                    isInferenceWired = false,
                    showOnboarding = false,
                )
            }
        }
    }

    fun reopenModelSetup() {
        _uiState.update { it.copy(showOnboarding = true) }
    }

    fun updateComposerText(text: String) {
        _uiState.update { it.copy(composerText = text) }
    }

    fun attachGalleryUri(uri: Uri?) {
        _uiState.update { it.copy(pendingAttachmentUri = uri?.toString()) }
    }

    fun attachCameraBitmap(bitmap: Bitmap?) {
        if (bitmap == null) return
        viewModelScope.launch(Dispatchers.IO) {
            if (!attachDir.exists()) attachDir.mkdirs()
            val outFile = File(attachDir, "cam_${System.currentTimeMillis()}.jpg")
            FileOutputStream(outFile).use { fos ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 88, fos)
            }
            _uiState.update { it.copy(pendingAttachmentUri = Uri.fromFile(outFile).toString()) }
        }
    }

    fun clearAttachment() {
        _uiState.update { it.copy(pendingAttachmentUri = null) }
    }

    fun setThinkingMode(mode: ThinkingMode) {
        val state = _uiState.value
        val active = state.activeConversation ?: return
        val updated = active.copy(thinkingMode = mode, updatedAtMs = System.currentTimeMillis())
        persistConversationUpdate(updated)
    }

    fun setWebSearchEnabled(enabled: Boolean) {
        _uiState.update { it.copy(webSearchEnabled = enabled) }
    }

    fun selectConversation(conversationId: String) {
        if (_uiState.value.isGenerating) return
        val list = _uiState.value.conversations
        val chosen = list.firstOrNull { it.id == conversationId } ?: return
        _uiState.update { it.copy(activeConversationId = chosen.id) }
        viewModelScope.launch(Dispatchers.IO) {
            runtimeCoordinator.resetConversation()
            store.save(ConversationStoreSnapshot(chosen.id, _uiState.value.conversations))
        }
    }

    fun createNewConversation() {
        if (_uiState.value.isGenerating) return
        val fresh = store.newConversation()
        val updatedList = listOf(fresh) + _uiState.value.conversations
        _uiState.update {
            it.copy(
                conversations = updatedList,
                activeConversationId = fresh.id,
                composerText = "",
                pendingAttachmentUri = null,
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
            runtimeCoordinator.resetConversation()
            store.save(ConversationStoreSnapshot(fresh.id, updatedList))
        }
    }

    fun sendMessage() {
        val state = _uiState.value
        if (state.isGenerating) return
        val prompt = state.composerText.trim()
        val attachment = state.pendingAttachmentUri
        if (prompt.isEmpty() && attachment == null) return

        val conv = state.activeConversation ?: store.newConversation()
        val now = System.currentTimeMillis()
        val userMsg = ChatMessage(
            id = "u-$now",
            role = ChatRole.USER,
            text = prompt.ifEmpty {
                if (state.isInferenceWired && runtimeCoordinator.isSessionReady) {
                    "Photo attached (vision encoder not wired in this text-only EXL3 build)."
                } else {
                    "Photo attached (preview transcript)."
                }
            },
            attachmentUri = attachment,
            timestampMs = now,
        )

        val newTitle = if (conv.messages.isEmpty()) {
            userMsg.text.take(36).ifBlank { "Inkling Conversation" }
        } else {
            conv.title
        }

        if (!state.isInferenceWired || !runtimeCoordinator.isSessionReady) {
            val previewReply = ChatMessage(
                id = "a-${now + 1}",
                role = ChatRole.ASSISTANT,
                text = buildHonestPreviewNotice(
                    hasAttachment = attachment != null,
                    thinkingMode = conv.thinkingMode,
                    modelState = state.modelAvailability,
                ),
                thinkingSummary = "Preview only · Thinking setting: ${conv.thinkingMode.label}",
                timestampMs = now + 1,
            )
            val withPreview = conv.copy(
                title = newTitle,
                updatedAtMs = now + 1,
                kvCheckpointPath = null,
                kvCursorPos = 0,
                messages = conv.messages + userMsg + previewReply,
            )
            persistConversationUpdate(withPreview)
            _uiState.update {
                it.copy(
                    composerText = "",
                    pendingAttachmentUri = null,
                    isGenerating = false,
                    liveTokensPerSec = null,
                )
            }
            return
        }

        // Real on-device Vulkan + KleidiAI EXL3 streaming generation
        val assistantMsgId = "a-${now + 1}"
        val attachmentNote = if (attachment != null) " · Vision encoding not wired (text-only EXL3)" else ""
        val initialReply = ChatMessage(
            id = assistantMsgId,
            role = ChatRole.ASSISTANT,
            text = "",
            thinkingSummary = "Running on-device (${conv.thinkingMode.label})$attachmentNote",
            timestampMs = now + 1,
        )
        val startedConv = conv.copy(
            title = newTitle,
            updatedAtMs = now + 1,
            messages = conv.messages + userMsg + initialReply,
        )
        cancelRequested.set(false)
        persistConversationUpdate(startedConv, saveToDisk = false)
        _uiState.update {
            it.copy(
                composerText = "",
                pendingAttachmentUri = null,
                isGenerating = true,
                liveTokensPerSec = null,
            )
        }

        val webEnabled = state.webSearchEnabled
        val todayIso = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())
        val baseWireMessages = buildList {
            if (webEnabled) {
                add(
                    ChatWireMessage(
                        role = "system",
                        content = WebSearchTool.buildSystemPrompt(todayIso),
                    )
                )
            }
            (conv.messages + userMsg)
                .filterNot { it.text.startsWith("[UI Preview") || it.text.startsWith("[Native Inference Error]") }
                .forEach { msg ->
                    val role = if (msg.role == ChatRole.USER) "user" else "assistant"
                    add(ChatWireMessage(role = role, content = msg.text))
                }
        }
        val toolsJson = if (webEnabled) WebSearchTool.TOOLS_SCHEMA_JSON else ""
        val maxNewTokens = (conv.thinkingMode.maxReasoningTokens + 512).coerceIn(128, 2048)
        val ckptFile = conv.kvCheckpointPath?.let(::File) ?: File(ckptDir, "${conv.id}.ingckpt")

        InklingInferenceService.updateStatus(appContext, "Generating response on-device...")
        generationJob = viewModelScope.launch(Dispatchers.IO) {
            val contentBuf = StringBuilder()
            val reasoningBuf = StringBuilder()
            val searchedQueries = mutableListOf<String>()
            val turnMessages = baseWireMessages.toMutableList()
            var lastLiveTokS = 0.0
            var totalGeneratedTokens = 0
            var firstRoundReusedKv = 0
            var lastRoundRes = NativeGenerateResult()
            val maxToolRounds = if (webEnabled) 2 else 1

            for (round in 1..maxToolRounds) {
                if (cancelRequested.get()) {
                    lastRoundRes = lastRoundRes.copy(finishReason = "canceled")
                    break
                }
                contentBuf.setLength(0)
                val roundRes = runCatching {
                    runtimeCoordinator.generateChatStreamingWithTools(
                        messages = turnMessages,
                        toolsJson = toolsJson,
                        thinkingMode = conv.thinkingMode,
                        maxNewTokens = maxNewTokens,
                        temperature = 0.0f,
                        kvCkptFile = ckptFile,
                        shouldCancel = cancelRequested::get,
                    ) { reasoningDelta, contentDelta, liveTokS ->
                        if (reasoningDelta.isNotEmpty()) reasoningBuf.append(reasoningDelta)
                        if (contentDelta.isNotEmpty()) contentBuf.append(contentDelta)
                        if (liveTokS > 0.0) lastLiveTokS = liveTokS

                        val liveSummary = buildLiveThinkingSummary(
                            mode = conv.thinkingMode,
                            reasoningText = reasoningBuf.toString(),
                            attachmentNote = attachmentNote,
                        )
                        updateStreamingMessage(
                            conversationId = conv.id,
                            messageId = assistantMsgId,
                            text = contentBuf.toString(),
                            thinkingSummary = liveSummary,
                            liveTokPerSec = lastLiveTokS.takeIf { it > 0.0 },
                        )
                    }
                }.getOrElse { ex ->
                    NativeGenerateResult(
                        finishReason = "error",
                        error = ex.message ?: "Native inference exception",
                    )
                }

                lastRoundRes = roundRes
                totalGeneratedTokens += roundRes.generatedTokens
                if (round == 1) firstRoundReusedKv = roundRes.reusedKvTokens

                if (roundRes.error.isNotBlank() || cancelRequested.get() || roundRes.toolCalls.isEmpty() || round >= maxToolRounds) {
                    break
                }

                // Model invoked native host tool(s): execute locally on device and resume with tool result.
                turnMessages.add(
                    ChatWireMessage(
                        role = "assistant",
                        content = contentBuf.toString().takeIf { it.isNotEmpty() },
                        toolCalls = roundRes.toolCalls,
                    )
                )
                for (tc in roundRes.toolCalls) {
                    if (cancelRequested.get()) break
                    if (tc.name == WebSearchTool.TOOL_NAME) {
                        val query = WebSearchTool.extractQueryFromArguments(tc.argumentsJson)
                            .ifBlank { userMsg.text.trim().take(160) }
                        searchedQueries.add(query)
                        Log.i("InklingWebSearch", "tool_invoke id=${tc.id} query=\"$query\" args=${tc.argumentsJson}")
                        updateStreamingMessage(
                            conversationId = conv.id,
                            messageId = assistantMsgId,
                            text = "",
                            thinkingSummary = "Searching web: \"$query\"...",
                            liveTokPerSec = lastLiveTokS.takeIf { it > 0.0 },
                        )
                        val sr = webSearchTool.search(query)
                        Log.i(
                            "InklingWebSearch",
                            "tool_result ok=${sr.ok} items=${sr.items.size} chars=${sr.formattedForModel.length} err=${sr.error}",
                        )
                        turnMessages.add(
                            ChatWireMessage(
                                role = "tool",
                                name = tc.name,
                                toolCallId = tc.id,
                                content = sr.formattedForModel,
                            )
                        )
                    } else {
                        Log.w("InklingWebSearch", "unsupported_tool name=${tc.name}")
                        turnMessages.add(
                            ChatWireMessage(
                                role = "tool",
                                name = tc.name,
                                toolCallId = tc.id,
                                content = "Tool '${tc.name}' is not available on this host. Only '${WebSearchTool.TOOL_NAME}' is supported.",
                            )
                        )
                    }
                }
            }

            val res = lastRoundRes
            InklingInferenceService.stop(appContext)

            val hasError = res.error.isNotBlank()
            val finalText = when {
                hasError -> "[Native Inference Error] ${res.error}"
                contentBuf.isNotEmpty() -> contentBuf.toString()
                res.finishReason == "canceled" -> "[Generation stopped]"
                else -> "(No output tokens emitted)"
            }
            val measuredTokS = when {
                hasError -> null
                res.decodeTokPerSec > 0.0 -> res.decodeTokPerSec
                lastLiveTokS > 0.0 -> lastLiveTokS
                else -> null
            }
            val finalSummary = if (hasError) {
                "Error · ${res.error}"
            } else {
                val rSnippet = reasoningBuf.toString().trim().replace('\n', ' ').takeLast(96)
                val rPart = if (rSnippet.isNotEmpty()) " · $rSnippet" else ""
                val kvTag = if (res.kvLastFull) "4-slot KV" else "8-slot KV"
                val webPart = if (searchedQueries.isNotEmpty()) {
                    " · Web: \"${searchedQueries.joinToString("; ").take(64)}\""
                } else ""
                val reportTokens = if (totalGeneratedTokens > 0) totalGeneratedTokens else res.generatedTokens
                "${conv.thinkingMode.label} · $reportTokens tok · reused $firstRoundReusedKv · $kvTag$webPart$attachmentNote$rPart"
            }

            val savedCkptPath = if (!hasError && res.checkpointSaved && res.kvCursorPos > 0) {
                ckptFile.absolutePath
            } else {
                null
            }
            val savedCursorPos = if (savedCkptPath != null) res.kvCursorPos else 0

            _uiState.update { current ->
                val targetConv = current.conversations.firstOrNull { it.id == conv.id } ?: startedConv
                val finalMessages = targetConv.messages.map { m ->
                    if (m.id == assistantMsgId) {
                        m.copy(text = finalText, thinkingSummary = finalSummary, timestampMs = System.currentTimeMillis())
                    } else {
                        m
                    }
                }
                val finalConv = targetConv.copy(
                    updatedAtMs = System.currentTimeMillis(),
                    kvCheckpointPath = savedCkptPath,
                    kvCursorPos = savedCursorPos,
                    messages = finalMessages,
                )
                val others = current.conversations.filterNot { it.id == conv.id }
                val merged = (listOf(finalConv) + others).sortedByDescending { it.updatedAtMs }
                store.save(ConversationStoreSnapshot(current.activeConversationId, merged))
                current.copy(
                    conversations = merged,
                    isGenerating = false,
                    liveTokensPerSec = measuredTokS,
                )
            }
        }
    }

    private fun buildLiveThinkingSummary(
        mode: ThinkingMode,
        reasoningText: String,
        attachmentNote: String,
    ): String {
        val tail = reasoningText.trim().replace('\n', ' ').takeLast(96)
        return if (tail.isNotEmpty()) {
            "Thinking (${mode.label}): $tail$attachmentNote"
        } else {
            "On-Device (${mode.label})$attachmentNote"
        }
    }

    private fun updateStreamingMessage(
        conversationId: String,
        messageId: String,
        text: String,
        thinkingSummary: String,
        liveTokPerSec: Double?,
    ) {
        _uiState.update { current ->
            val updatedList = current.conversations.map { c ->
                if (c.id != conversationId) c
                else c.copy(
                    messages = c.messages.map { m ->
                        if (m.id == messageId) m.copy(text = text, thinkingSummary = thinkingSummary) else m
                    }
                )
            }
            current.copy(
                conversations = updatedList,
                liveTokensPerSec = liveTokPerSec ?: current.liveTokensPerSec,
            )
        }
    }

    fun stopGeneration() {
        if (!_uiState.value.isGenerating) return
        cancelRequested.set(true)
        runtimeCoordinator.cancelGeneration()
        // The finishing request releases the foreground service and allows the next Send.
    }

    fun purchaseRemoveAds(activity: Activity) {
        monetizationProvider.purchaseRemoveAds(activity)
    }

    fun restorePurchases() {
        monetizationProvider.restorePurchases()
    }

    private fun persistConversationUpdate(updated: ConversationRecord, saveToDisk: Boolean = true) {
        _uiState.update { current ->
            val others = current.conversations.filterNot { it.id == updated.id }
            val merged = (listOf(updated) + others).sortedByDescending { it.updatedAtMs }
            current.copy(conversations = merged, activeConversationId = updated.id)
        }
        if (saveToDisk) {
            viewModelScope.launch(Dispatchers.IO) {
                val snap = ConversationStoreSnapshot(
                    activeConversationId = updated.id,
                    conversations = _uiState.value.conversations,
                )
                store.save(snap)
            }
        }
    }

    private fun buildHonestPreviewNotice(
        hasAttachment: Boolean,
        thinkingMode: ThinkingMode,
        modelState: ModelAvailability,
    ): String {
        val modelDetail = when (modelState) {
            is ModelAvailability.Ready -> "Verified artifact present (${modelState.verifiedBytes} bytes)"
            else -> "No pinned/verified Inkling-2-Mini artifact loaded"
        }
        val attachDetail = if (hasAttachment) " Photo attachment queued locally for future vision wiring." else ""
        return "[UI Preview — Inference Not Wired] Local EXL3/vision runtime execution, tok/s timing, and model kv_ckpt_v1 checkpoints are not active in this build ($modelDetail; selected Thinking: ${thinkingMode.label}).$attachDetail Your transcript is saved locally."
    }

    override fun onCleared() {
        super.onCleared()
        downloadJob?.cancel()
        cancelRequested.set(true)
        generationJob?.cancel()
        // Keep the loaded PortableEngine session alive in RuntimeSessionStore across Back + warm relaunch
        // in the same process; only cancel any active generation turn and stop the foreground service.
        runtimeCoordinator.cancelGeneration()
        InklingInferenceService.stop(appContext)
        monetizationProvider.shutdown()
    }

    class Factory(
        private val appContext: Context,
        private val monetizationProvider: MonetizationProvider,
    ) : ViewModelProvider.Factory {
        @Suppress("UNCHECKED_CAST")
        override fun <T : ViewModel> create(modelClass: Class<T>): T {
            return MainViewModel(appContext.applicationContext, monetizationProvider) as T
        }
    }
}
