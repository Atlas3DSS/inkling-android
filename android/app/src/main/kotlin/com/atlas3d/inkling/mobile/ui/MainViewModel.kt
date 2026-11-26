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
import com.atlas3d.inkling.mobile.runtime.ArrayRoutingMode
import com.atlas3d.inkling.mobile.runtime.ChatRuntimeCoordinator
import com.atlas3d.inkling.mobile.runtime.ChatWireMessage
import com.atlas3d.inkling.mobile.runtime.DeviceMemoryBudget
import com.atlas3d.inkling.mobile.runtime.FastTalkerCatalog
import com.atlas3d.inkling.mobile.runtime.FastTalkerCoordinator
import com.atlas3d.inkling.mobile.runtime.FastTalkerSessionStore
import com.atlas3d.inkling.mobile.runtime.HomeBrainClient
import com.atlas3d.inkling.mobile.runtime.HomeBrainConfig
import com.atlas3d.inkling.mobile.runtime.HomeBrainConfigStore
import com.atlas3d.inkling.mobile.runtime.InklingNativeBridge
import com.atlas3d.inkling.mobile.runtime.NativeGenerateResult
import com.atlas3d.inkling.mobile.runtime.RuntimeSessionStore
import com.atlas3d.inkling.mobile.runtime.TinyArrayTools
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
    val isFastTalkerReady: Boolean = false,
    val fastTalkerLabel: String = "",
    val arrayRoutingMode: ArrayRoutingMode = ArrayRoutingMode.AUTO,
    val homeBrainUrlInput: String = "",
    val homeBrainStatus: String = "Not configured (local LAN only)",
    val homeBrainReachable: Boolean = false,
    val homeBrainModelId: String = "",
    val activeTierBadge: String = "On-Device",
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
        get() = modelAvailability is ModelAvailability.Ready || isFastTalkerReady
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
    private val fastTalkerCoordinator: FastTalkerCoordinator = FastTalkerSessionStore.getOrCreate()
    private val homeBrainConfigStore = HomeBrainConfigStore(File(appContext.filesDir, "home_brain_v1.json"))
    private val homeBrainClient = HomeBrainClient()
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

    private fun candidateFastTalkerRoots(): List<File> {
        val roots = mutableListOf(File(modelsDir, "fast_talker"), modelsDir)
        appContext.getExternalFilesDir(null)?.let { extRoot ->
            roots.add(File(extRoot, "models/fast_talker"))
            roots.add(File(extRoot, "models"))
        }
        return roots
    }

    private fun loadInitialState() {
        val snap = store.load()
        val hbCfg = homeBrainConfigStore.load()
        val cachedReady = RuntimeSessionStore.cachedVerifiedReady
        if (runtimeCoordinator.isSessionReady && cachedReady != null) {
            _uiState.update {
                it.copy(
                    modelAvailability = cachedReady,
                    showOnboarding = false,
                    isPreviewShellMode = false,
                    isInferenceWired = true,
                    isFastTalkerReady = fastTalkerCoordinator.isReady,
                    fastTalkerLabel = fastTalkerCoordinator.modelLabel,
                    arrayRoutingMode = hbCfg.routingMode,
                    homeBrainUrlInput = hbCfg.baseUrl,
                    activeTierBadge = if (fastTalkerCoordinator.isReady && hbCfg.routingMode != ArrayRoutingMode.INKLING) "Fast 0.8B" else "Inkling",
                    isModelLoading = false,
                    modelLoadError = null,
                    hardwareSummary = RuntimeSessionStore.cachedHardwareSummary ?: it.hardwareSummary,
                    conversations = snap.conversations,
                    activeConversationId = snap.activeConversationId,
                )
            }
            if (hbCfg.baseUrl.isNotBlank()) testHomeBrainConnectionAsync(hbCfg.baseUrl)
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
                isFastTalkerReady = fastTalkerCoordinator.isReady,
                fastTalkerLabel = fastTalkerCoordinator.modelLabel,
                arrayRoutingMode = hbCfg.routingMode,
                homeBrainUrlInput = hbCfg.baseUrl,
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

            // Tier 1: Detect & load verified 0.8B Fast Talker (~0.5s) first so the Tiny Array is hot immediately.
            var fastReady = fastTalkerCoordinator.isReady
            var fastLabel = fastTalkerCoordinator.modelLabel
            if (!fastReady && fastTalkerCoordinator.isNativeLoaded) {
                val detected = FastTalkerCatalog.detectVerified(candidateFastTalkerRoots()) { f ->
                    InklingNativeBridge.sha256FileHex(f.absolutePath)
                        ?: ModelDownloadManager.computeSha256Java(f)
                }
                if (detected != null) {
                    val (spec, file) = detected
                    val openFt = fastTalkerCoordinator.open(file, spec.displayName, maxCtx = 4096, nThreads = 4)
                    if (openFt.ok) {
                        fastReady = true
                        fastLabel = spec.displayName
                        Log.i("InklingArray", "tier1_fast_talker_ready model=${spec.displayName} file=${file.name}")
                    } else {
                        Log.w("InklingArray", "tier1_fast_talker_failed err=${openFt.error}")
                    }
                }
            }
            if (fastReady) {
                _uiState.update {
                    it.copy(
                        isFastTalkerReady = true,
                        fastTalkerLabel = fastLabel,
                        activeTierBadge = if (it.arrayRoutingMode == ArrayRoutingMode.INKLING) "Inkling" else "Fast 0.8B",
                    )
                }
            }
            val savedHomeUrl = _uiState.value.homeBrainUrlInput
            if (savedHomeUrl.isNotBlank()) {
                testHomeBrainConnectionAsync(savedHomeUrl)
            }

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
                        val tier1Prefix = if (fastReady) "Array: $fastLabel + " else ""
                        val summary = "$tier1Prefix$backendLabel · ${localScan.exl3Layers}L EXL3 · ${expertCacheMb}M LRU"
                        RuntimeSessionStore.cachedVerifiedReady = ready
                        RuntimeSessionStore.cachedHardwareSummary = summary
                        _uiState.update {
                            it.copy(
                                modelAvailability = ready,
                                showOnboarding = false,
                                isPreviewShellMode = false,
                                isInferenceWired = true,
                                isFastTalkerReady = fastReady,
                                fastTalkerLabel = fastLabel,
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

    fun setArrayRoutingMode(mode: ArrayRoutingMode) {
        val badge = when (mode) {
            ArrayRoutingMode.AUTO -> if (_uiState.value.isFastTalkerReady) "Fast 0.8B" else "Inkling"
            ArrayRoutingMode.FAST_ONLY -> "Fast 0.8B"
            ArrayRoutingMode.INKLING -> "Inkling"
            ArrayRoutingMode.HOME_BRAIN -> "Home LAN"
        }
        _uiState.update { it.copy(arrayRoutingMode = mode, activeTierBadge = badge) }
        val url = _uiState.value.homeBrainUrlInput
        viewModelScope.launch(Dispatchers.IO) {
            homeBrainConfigStore.save(HomeBrainConfig(baseUrl = url, routingMode = mode))
        }
    }

    fun updateHomeBrainUrlInput(url: String) {
        _uiState.update { it.copy(homeBrainUrlInput = url) }
    }

    fun saveAndTestHomeBrainUrl() {
        val raw = _uiState.value.homeBrainUrlInput.trim()
        val mode = _uiState.value.arrayRoutingMode
        if (raw.isEmpty()) {
            _uiState.update {
                it.copy(
                    homeBrainUrlInput = "",
                    homeBrainReachable = false,
                    homeBrainModelId = "",
                    homeBrainStatus = "Cleared (local LAN disabled)",
                )
            }
            viewModelScope.launch(Dispatchers.IO) {
                homeBrainConfigStore.save(HomeBrainConfig(baseUrl = "", routingMode = mode))
            }
            return
        }
        val norm = homeBrainClient.normalizeBaseUrl(raw)
        if (!homeBrainClient.isLocalLanUrl(norm)) {
            _uiState.update {
                it.copy(
                    homeBrainReachable = false,
                    homeBrainStatus = "Blocked: local LAN IP/hostname only (192.168.x.x / 10.x.x.x / .local)",
                )
            }
            return
        }
        _uiState.update { it.copy(homeBrainUrlInput = norm, homeBrainStatus = "Checking $norm...") }
        viewModelScope.launch(Dispatchers.IO) {
            homeBrainConfigStore.save(HomeBrainConfig(baseUrl = norm, routingMode = mode))
        }
        testHomeBrainConnectionAsync(norm)
    }

    private fun testHomeBrainConnectionAsync(url: String) {
        viewModelScope.launch(Dispatchers.IO) {
            val h = homeBrainClient.checkHealth(url)
            _uiState.update {
                if (h.reachable) {
                    it.copy(
                        homeBrainReachable = true,
                        homeBrainModelId = h.modelId,
                        homeBrainStatus = "Connected · ${h.modelId} (${"%.0f".format(h.rttMs)} ms LAN)",
                    )
                } else {
                    it.copy(
                        homeBrainReachable = false,
                        homeBrainModelId = "",
                        homeBrainStatus = "Offline (${h.error.take(48)})",
                    )
                }
            }
        }
    }

    fun selectConversation(conversationId: String) {
        if (_uiState.value.isGenerating) return
        val list = _uiState.value.conversations
        val chosen = list.firstOrNull { it.id == conversationId } ?: return
        _uiState.update { it.copy(activeConversationId = chosen.id) }
        viewModelScope.launch(Dispatchers.IO) {
            runtimeCoordinator.resetConversation()
            fastTalkerCoordinator.resetKv()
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
            fastTalkerCoordinator.resetKv()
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

        val hasAnyLiveRuntime = (state.isInferenceWired && runtimeCoordinator.isSessionReady) ||
            fastTalkerCoordinator.isReady ||
            (state.arrayRoutingMode == ArrayRoutingMode.HOME_BRAIN && state.homeBrainUrlInput.isNotBlank())
        if (!hasAnyLiveRuntime) {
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

        // 3-Tier Tiny Array execution:
        //   Tier 1: Qwen3.8/3.5-0.8B Fast Talker (ARM64 KleidiAI, ~63 tok/s, fast native web_search + triage)
        //   Tier 2: Inkling-2-Mini On-Device (Adreno Vulkan EXL3)
        //   Tier 3: #872 Local LAN Home Brain (user-configured ingine-serve, zero cloud)
        val assistantMsgId = "a-${now + 1}"
        val attachmentNote = if (attachment != null) " · Vision encoding not wired (text-only)" else ""
        val routingMode = state.arrayRoutingMode
        val fastAvailable = fastTalkerCoordinator.isReady
        val inklingAvailable = state.isInferenceWired && runtimeCoordinator.isSessionReady
        val homeUrl = state.homeBrainUrlInput.trim()
        val homeAvailable = homeUrl.isNotBlank() && homeBrainClient.isLocalLanUrl(homeUrl)
        val startWithHome = routingMode == ArrayRoutingMode.HOME_BRAIN && homeAvailable
        val startWithFast = !startWithHome &&
            ((routingMode == ArrayRoutingMode.AUTO && fastAvailable) ||
                (routingMode == ArrayRoutingMode.FAST_ONLY && fastAvailable) ||
                (!inklingAvailable && fastAvailable))
        val initialTierBadge = when {
            startWithHome -> "Home LAN"
            startWithFast -> "Fast 0.8B"
            else -> "Inkling"
        }

        val initialReply = ChatMessage(
            id = assistantMsgId,
            role = ChatRole.ASSISTANT,
            text = "",
            thinkingSummary = "Running on $initialTierBadge (${conv.thinkingMode.label})$attachmentNote",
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
                activeTierBadge = initialTierBadge,
            )
        }

        val webEnabled = state.webSearchEnabled
        val todayIso = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())
        val rawHistoryMessages = (conv.messages + userMsg)
            .filterNot { it.text.startsWith("[UI Preview") || it.text.startsWith("[Native Inference Error]") }
            .map { msg ->
                val role = if (msg.role == ChatRole.USER) "user" else "assistant"
                ChatWireMessage(role = role, content = msg.text)
            }
        val maxNewTokens = (conv.thinkingMode.maxReasoningTokens + 512).coerceIn(128, 2048)
        val ckptFile = conv.kvCheckpointPath?.let(::File) ?: File(ckptDir, "${conv.id}.ingckpt")

        InklingInferenceService.updateStatus(appContext, "Generating on $initialTierBadge...")
        generationJob = viewModelScope.launch(Dispatchers.IO) {
            val contentBuf = StringBuilder()
            val reasoningBuf = StringBuilder()
            val searchedQueries = mutableListOf<String>()
            val webContextNotes = mutableListOf<String>()
            var lastLiveTokS = 0.0
            var totalGeneratedTokens = 0
            var firstRoundReusedKv = 0
            var finalTierTrail = initialTierBadge
            var finalHomeTtftMs: Double? = null
            var lastRoundRes = NativeGenerateResult()
            var escalateTarget: String? = null
            var escalateReason = ""

            // ---- TIER 1: 0.8B Fast Talker (handles instant chat, fast web_search, and escalation triage) ----
            if (startWithFast) {
                val allowEscalateInkling = (routingMode == ArrayRoutingMode.AUTO) && inklingAvailable
                val allowEscalateHome = (routingMode == ArrayRoutingMode.AUTO) && homeAvailable
                val ftToolsJson = TinyArrayTools.buildToolsSchemaJson(
                    webSearchEnabled = webEnabled,
                    inklingAvailable = allowEscalateInkling,
                    homeBrainAvailable = allowEscalateHome,
                )
                val ftSysPrompt = TinyArrayTools.buildFastTalkerSystemPrompt(
                    localDateIso = todayIso,
                    webSearchEnabled = webEnabled,
                    inklingAvailable = allowEscalateInkling,
                    homeBrainAvailable = allowEscalateHome,
                )
                val ftMessages = mutableListOf(ChatWireMessage(role = "system", content = ftSysPrompt))
                ftMessages.addAll(rawHistoryMessages)

                val ftMaxRounds = if (webEnabled || allowEscalateInkling || allowEscalateHome) 2 else 1

                for (round in 1..ftMaxRounds) {
                    if (cancelRequested.get()) {
                        lastRoundRes = lastRoundRes.copy(finishReason = "canceled")
                        break
                    }
                    // Round 1 with tools uses an 80-token reasoning budget at Off (~1.5s on 0.8B)
                    // so the tiny 0.8B reliably decides web_search / escalation without rambling;
                    // Round 2 (synthesizing live web results) uses a 64-token budget at Off (~1.1s)
                    // so the 0.8B reads the retrieved snippets accurately without conflating headlines.
                    val roundHasTools = (round == 1 && ftToolsJson.isNotEmpty())
                    val roundIsToolSynthesis = (round > 1)
                    val roundEnableThinking = if (roundHasTools || roundIsToolSynthesis) true else (conv.thinkingMode != ThinkingMode.OFF)
                    val roundReasoningBudget = when {
                        !roundEnableThinking -> 0
                        conv.thinkingMode == ThinkingMode.OFF && roundIsToolSynthesis -> 64
                        conv.thinkingMode == ThinkingMode.OFF -> 80
                        conv.thinkingMode == ThinkingMode.LOW -> 192
                        else -> 384
                    }
                    contentBuf.setLength(0)
                    val roundRes = runCatching {
                        fastTalkerCoordinator.generateChatStreamingWithTools(
                            messages = ftMessages,
                            toolsJson = if (round == 1) ftToolsJson else "",
                            enableThinking = roundEnableThinking,
                            reasoningBudgetTokens = roundReasoningBudget,
                            maxNewTokens = maxNewTokens.coerceAtMost(768),
                            temperature = 0.0f,
                            shouldCancel = cancelRequested::get,
                        ) { reasoningDelta, contentDelta, liveTokS ->
                            if (reasoningDelta.isNotEmpty() && conv.thinkingMode != ThinkingMode.OFF) {
                                reasoningBuf.append(reasoningDelta)
                            }
                            if (contentDelta.isNotEmpty()) contentBuf.append(contentDelta)
                            if (liveTokS > 0.0) lastLiveTokS = liveTokS
                            val statusText = if (contentBuf.isEmpty() && roundHasTools && conv.thinkingMode == ThinkingMode.OFF) {
                                "Fast 0.8B · Routing..."
                            } else {
                                "Fast 0.8B · ${buildLiveThinkingSummary(conv.thinkingMode, reasoningBuf.toString(), attachmentNote)}"
                            }
                            updateStreamingMessage(
                                conversationId = conv.id,
                                messageId = assistantMsgId,
                                text = contentBuf.toString(),
                                thinkingSummary = statusText,
                                liveTokPerSec = lastLiveTokS.takeIf { it > 0.0 },
                            )
                        }
                    }.getOrElse { ex ->
                        NativeGenerateResult(finishReason = "error", error = ex.message ?: "Fast Talker error")
                    }

                    lastRoundRes = roundRes
                    totalGeneratedTokens += roundRes.generatedTokens
                    if (round == 1) firstRoundReusedKv = roundRes.reusedKvTokens

                    if (roundRes.error.isNotBlank() || cancelRequested.get() || roundRes.toolCalls.isEmpty()) {
                        break
                    }

                    val escHome = roundRes.toolCalls.firstOrNull { it.name == TinyArrayTools.TOOL_ESCALATE_HOME_BRAIN }
                    val escInk = roundRes.toolCalls.firstOrNull { it.name == TinyArrayTools.TOOL_ESCALATE_INKLING }
                    if (escHome != null && homeAvailable) {
                        escalateTarget = "home"
                        escalateReason = TinyArrayTools.extractReasonFromArguments(escHome.argumentsJson)
                        Log.i("InklingArray", "escalate tier1->tier3 reason=\"$escalateReason\"")
                        break
                    }
                    if (escInk != null && inklingAvailable) {
                        escalateTarget = "inkling"
                        escalateReason = TinyArrayTools.extractReasonFromArguments(escInk.argumentsJson)
                        Log.i("InklingArray", "escalate tier1->tier2 reason=\"$escalateReason\"")
                        break
                    }

                    if (round >= ftMaxRounds) break

                    ftMessages.add(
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
                            Log.i("InklingWebSearch", "fast_tool_invoke id=${tc.id} query=\"$query\"")
                            updateStreamingMessage(
                                conversationId = conv.id,
                                messageId = assistantMsgId,
                                text = "",
                                thinkingSummary = "Fast 0.8B · Searching web: \"$query\"...",
                                liveTokPerSec = lastLiveTokS.takeIf { it > 0.0 },
                            )
                            val sr = webSearchTool.search(query)
                            Log.i("InklingWebSearch", "fast_tool_result ok=${sr.ok} items=${sr.items.size} chars=${sr.formattedForModel.length} err=${sr.error}")
                            webContextNotes.add(sr.formattedForModel)
                            ftMessages.add(
                                ChatWireMessage(
                                    role = "tool",
                                    name = tc.name,
                                    toolCallId = tc.id,
                                    content = sr.formattedForModel,
                                )
                            )
                        } else {
                            ftMessages.add(
                                ChatWireMessage(
                                    role = "tool",
                                    name = tc.name,
                                    toolCallId = tc.id,
                                    content = "Tool '${tc.name}' unavailable.",
                                )
                            )
                        }
                    }
                }
            }

            // Helper to execute Tier 3 (#872 Home Brain Local LAN server) with optional fallback to Tier 2.
            suspend fun runTier3HomeBrain(trailPrefix: String, fallbackToInkling: Boolean): Boolean {
                finalTierTrail = if (trailPrefix.isNotBlank()) "$trailPrefix -> Home LAN" else "Home LAN"
                _uiState.update { it.copy(activeTierBadge = "Home LAN") }
                contentBuf.setLength(0)
                reasoningBuf.setLength(0)
                updateStreamingMessage(
                    conversationId = conv.id,
                    messageId = assistantMsgId,
                    text = "",
                    thinkingSummary = if (escalateReason.isNotBlank()) "Escalating to Home Brain LAN ($escalateReason)..." else "Streaming from Home Brain LAN...",
                    liveTokPerSec = null,
                )
                val hbMessages = buildList {
                    if (webContextNotes.isNotEmpty()) {
                        add(ChatWireMessage(role = "system", content = "Today is $todayIso. Grounded web context:\n${webContextNotes.joinToString("\n")}"))
                    }
                    addAll(rawHistoryMessages)
                }
                val hbRes = homeBrainClient.streamChat(
                    rawBaseUrl = homeUrl,
                    messages = hbMessages,
                    thinkingMode = conv.thinkingMode,
                    modelIdHint = state.homeBrainModelId,
                    maxTokens = maxNewTokens,
                    shouldCancel = cancelRequested::get,
                ) { rDelta, cDelta, liveTokS ->
                    if (rDelta.isNotEmpty()) reasoningBuf.append(rDelta)
                    if (cDelta.isNotEmpty()) contentBuf.append(cDelta)
                    if (liveTokS > 0.0) lastLiveTokS = liveTokS
                    updateStreamingMessage(
                        conversationId = conv.id,
                        messageId = assistantMsgId,
                        text = contentBuf.toString(),
                        thinkingSummary = "$finalTierTrail · ${buildLiveThinkingSummary(conv.thinkingMode, reasoningBuf.toString(), attachmentNote)}",
                        liveTokPerSec = lastLiveTokS.takeIf { it > 0.0 },
                    )
                }
                if (hbRes.ok) {
                    Log.i("InklingArray", "tier3_home_done trail=\"$finalTierTrail\" model=${hbRes.modelId} tok=${hbRes.completionTokens} ttft_ms=${"%.1f".format(hbRes.firstTokenTtftMs)} tok_s=${"%.1f".format(hbRes.achievedTokPerSec)}")
                    finalHomeTtftMs = hbRes.firstTokenTtftMs
                    totalGeneratedTokens += hbRes.completionTokens
                    firstRoundReusedKv = hbRes.cachedPromptTokens
                    lastRoundRes = NativeGenerateResult(
                        promptTokens = hbRes.promptTokens,
                        reusedKvTokens = hbRes.cachedPromptTokens,
                        generatedTokens = hbRes.completionTokens,
                        decodeTokPerSec = hbRes.achievedTokPerSec,
                        finishReason = hbRes.finishReason,
                        backend = "home-brain-lan",
                        device = hbRes.modelId,
                    )
                    return true
                }
                if (fallbackToInkling && inklingAvailable && !cancelRequested.get()) {
                    Log.w("InklingArray", "tier3_home_failed fallback=tier2 err=${hbRes.error}")
                    escalateTarget = "inkling"
                    escalateReason = "Home LAN unreachable"
                    return false
                }
                lastRoundRes = NativeGenerateResult(finishReason = "error", error = hbRes.error)
                return false
            }

            var ranInkling = false

            // Direct Home Brain mode (or Tier 1 direct escalation to Tier 3)
            if (!cancelRequested.get() && (startWithHome || escalateTarget == "home")) {
                runTier3HomeBrain(
                    trailPrefix = if (startWithFast) "Fast 0.8B" else "",
                    fallbackToInkling = true,
                )
            }

            // ---- TIER 2: On-Device Inkling-2-Mini (direct, escalated from Tier 1, or Home LAN offline fallback) ----
            val runInkling = !cancelRequested.get() &&
                inklingAvailable &&
                ((!startWithFast && !startWithHome) || escalateTarget == "inkling")
            if (runInkling) {
                ranInkling = true
                finalTierTrail = if (startWithFast) "Fast 0.8B -> Inkling" else "Inkling"
                _uiState.update { it.copy(activeTierBadge = "Inkling") }
                contentBuf.setLength(0)
                reasoningBuf.setLength(0)
                if (startWithFast) {
                    updateStreamingMessage(
                        conversationId = conv.id,
                        messageId = assistantMsgId,
                        text = "",
                        thinkingSummary = if (escalateReason.isNotBlank()) "Escalating to Inkling-2-Mini ($escalateReason)..." else "Handing off to Inkling-2-Mini...",
                        liveTokPerSec = null,
                    )
                }
                // When Tier 1 Fast Talker already triaged the prompt and explicitly escalated to Tier 2,
                // omit redundant `web_search` tool boilerplate on Tier 2 so Inkling runs lean (~30 prompt tok)
                // and honors Thinking=Off directly without unlocking tool-thinking overhead.
                val allowTier2Web = !startWithFast && webEnabled && webContextNotes.isEmpty()
                val allowTier2EscalateHome = (routingMode == ArrayRoutingMode.AUTO) && homeAvailable && (escalateReason != "Home LAN unreachable")
                val tier2ToolsJson = TinyArrayTools.buildToolsSchemaJson(
                    webSearchEnabled = allowTier2Web,
                    inklingAvailable = false,
                    homeBrainAvailable = allowTier2EscalateHome,
                )
                val baseWireMessages = buildList {
                    if (allowTier2Web || webContextNotes.isNotEmpty() || allowTier2EscalateHome) {
                        val sysText = buildString {
                            if (allowTier2Web) {
                                append(WebSearchTool.buildSystemPrompt(todayIso))
                            } else {
                                append("Today is ").append(todayIso).append(".")
                            }
                            if (allowTier2EscalateHome) {
                                append(" If the task needs heavy server-class compute or the user asks for the home server, call `")
                                append(TinyArrayTools.TOOL_ESCALATE_HOME_BRAIN)
                                append("`.")
                            }
                            if (webContextNotes.isNotEmpty()) {
                                append("\nPrior search results:\n").append(webContextNotes.joinToString("\n"))
                            }
                        }
                        add(ChatWireMessage(role = "system", content = sysText))
                    }
                    addAll(rawHistoryMessages)
                }
                val turnMessages = baseWireMessages.toMutableList()
                val maxToolRounds = if (tier2ToolsJson.isNotEmpty()) 2 else 1
                var tier2EscalatedToHome = false

                for (round in 1..maxToolRounds) {
                    if (cancelRequested.get()) {
                        lastRoundRes = lastRoundRes.copy(finishReason = "canceled")
                        break
                    }
                    contentBuf.setLength(0)
                    val roundRes = runCatching {
                        runtimeCoordinator.generateChatStreamingWithTools(
                            messages = turnMessages,
                            toolsJson = if (round == 1) tier2ToolsJson else "",
                            thinkingMode = conv.thinkingMode,
                            maxNewTokens = maxNewTokens,
                            temperature = 0.0f,
                            kvCkptFile = ckptFile,
                            shouldCancel = cancelRequested::get,
                        ) { reasoningDelta, contentDelta, liveTokS ->
                            if (reasoningDelta.isNotEmpty()) reasoningBuf.append(reasoningDelta)
                            if (contentDelta.isNotEmpty()) contentBuf.append(contentDelta)
                            if (liveTokS > 0.0) lastLiveTokS = liveTokS
                            updateStreamingMessage(
                                conversationId = conv.id,
                                messageId = assistantMsgId,
                                text = contentBuf.toString(),
                                thinkingSummary = "$finalTierTrail · ${buildLiveThinkingSummary(conv.thinkingMode, reasoningBuf.toString(), attachmentNote)}",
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

                    if (roundRes.error.isNotBlank() || cancelRequested.get() || roundRes.toolCalls.isEmpty()) {
                        break
                    }

                    val escHome = roundRes.toolCalls.firstOrNull { it.name == TinyArrayTools.TOOL_ESCALATE_HOME_BRAIN }
                    if (escHome != null && allowTier2EscalateHome) {
                        escalateReason = TinyArrayTools.extractReasonFromArguments(escHome.argumentsJson)
                        Log.i("InklingArray", "escalate tier2->tier3 reason=\"$escalateReason\"")
                        tier2EscalatedToHome = true
                        break
                    }

                    if (round >= maxToolRounds) break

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
                            webContextNotes.add(sr.formattedForModel)
                            turnMessages.add(
                                ChatWireMessage(
                                    role = "tool",
                                    name = tc.name,
                                    toolCallId = tc.id,
                                    content = sr.formattedForModel,
                                )
                            )
                        } else {
                            turnMessages.add(
                                ChatWireMessage(
                                    role = "tool",
                                    name = tc.name,
                                    toolCallId = tc.id,
                                    content = "Tool '${tc.name}' is not available on this host.",
                                )
                            )
                        }
                    }
                }

                // True 3-tier cascade: Tier 1 (0.8B) -> Tier 2 (Inkling) -> Tier 3 (#872 Home Brain LAN)
                if (tier2EscalatedToHome && !cancelRequested.get()) {
                    runTier3HomeBrain(
                        trailPrefix = finalTierTrail,
                        fallbackToInkling = false,
                    )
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
                val kvTag = when {
                    finalHomeTtftMs != null -> "TTFT ${"%.0f".format(finalHomeTtftMs)} ms"
                    ranInkling -> if (res.kvLastFull) "4-slot KV" else "8-slot KV"
                    else -> "RAM-resident"
                }
                val webPart = if (searchedQueries.isNotEmpty()) {
                    " · Web: \"${searchedQueries.joinToString("; ").take(64)}\""
                } else ""
                val reportTokens = if (totalGeneratedTokens > 0) totalGeneratedTokens else res.generatedTokens
                "$finalTierTrail · ${conv.thinkingMode.label} · $reportTokens tok · reused $firstRoundReusedKv · $kvTag$webPart$attachmentNote$rPart"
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
        fastTalkerCoordinator.cancel()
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
        fastTalkerCoordinator.cancel()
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
