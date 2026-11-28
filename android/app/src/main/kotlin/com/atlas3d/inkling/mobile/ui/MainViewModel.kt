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
import com.atlas3d.inkling.mobile.runtime.AndroidSqliteVerifiedLedgerBackend
import com.atlas3d.inkling.mobile.runtime.ArrayRoutingMode
import com.atlas3d.inkling.mobile.runtime.ChatRuntimeCoordinator
import com.atlas3d.inkling.mobile.runtime.ChatWireMessage
import com.atlas3d.inkling.mobile.runtime.CopilotThoughtNarrator
import com.atlas3d.inkling.mobile.runtime.DeviceMemoryBudget
import com.atlas3d.inkling.mobile.runtime.FastTalkerCatalog
import com.atlas3d.inkling.mobile.runtime.FastTalkerCoordinator
import com.atlas3d.inkling.mobile.runtime.FastTalkerSessionStore
import com.atlas3d.inkling.mobile.runtime.HomeBrainClient
import com.atlas3d.inkling.mobile.runtime.HomeBrainConfig
import com.atlas3d.inkling.mobile.runtime.HomeBrainConfigStore
import com.atlas3d.inkling.mobile.runtime.InklingNativeBridge
import com.atlas3d.inkling.mobile.runtime.LedgerWriterRole
import com.atlas3d.inkling.mobile.runtime.NativeGenerateResult
import com.atlas3d.inkling.mobile.runtime.RuntimeSessionStore
import com.atlas3d.inkling.mobile.runtime.HybridClause1Result
import com.atlas3d.inkling.mobile.runtime.HybridTurnPath
import com.atlas3d.inkling.mobile.runtime.TinyArrayTools
import com.atlas3d.inkling.mobile.runtime.VerifiedLedgerFact
import com.atlas3d.inkling.mobile.runtime.VerifiedLedgerStore
import com.atlas3d.inkling.mobile.runtime.VoltronArrayPlan
import com.atlas3d.inkling.mobile.runtime.VoltronDeviceNames
import com.atlas3d.inkling.mobile.runtime.VoltronMeshService
import com.atlas3d.inkling.mobile.runtime.VoltronRole
import com.atlas3d.inkling.mobile.runtime.VoltronRolePlanner
import com.atlas3d.inkling.mobile.runtime.WebSearchTool
import com.atlas3d.inkling.mobile.runtime.ZeroFillerHybridOrchestrator
import com.atlas3d.inkling.mobile.service.InklingInferenceService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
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
    val voltronMeshEnabled: Boolean = false,
    val voltronPlan: VoltronArrayPlan? = null,
    val voltronServingPeerLabel: String = "",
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
    private val voltronMeshService = VoltronMeshService(appContext)
    private val verifiedLedgerStore = VerifiedLedgerStore(
        AndroidSqliteVerifiedLedgerBackend(File(appContext.filesDir, "verified_ledger.sqlite3"))
    )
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
    private var prewarmJob: Job? = null
    @Volatile private var lastPrewarmConvId: String = ""
    @Volatile private var lastPrewarmTimeMs: Long = 0L
    private val cancelRequested = AtomicBoolean()

    init {
        monetizationProvider.initialize()
        voltronMeshService.setPeerChatHandler { req, onDelta ->
            if (!runtimeCoordinator.isSessionReady) {
                NativeGenerateResult(finishReason = "error", error = "Inkling-2-Mini not loaded on this peer")
            } else {
                runtimeCoordinator.generateChatStreamingWithTools(
                    messages = req.messages,
                    toolsJson = "",
                    thinkingMode = req.thinkingMode,
                    maxNewTokens = req.maxTokens,
                    temperature = 0.0f,
                    kvCkptFile = null,
                    shouldCancel = { false },
                    onDelta = onDelta,
                )
            }
        }
        loadInitialState()
        viewModelScope.launch {
            voltronMeshService.isMeshEnabled.collect { enabled ->
                _uiState.update { it.copy(voltronMeshEnabled = enabled) }
            }
        }
        viewModelScope.launch {
            voltronMeshService.arrayPlan.collect { plan ->
                _uiState.update { it.copy(voltronPlan = plan) }
            }
        }
        viewModelScope.launch {
            voltronMeshService.servingPeerLabel.collect { label ->
                _uiState.update { it.copy(voltronServingPeerLabel = label) }
            }
        }
        voltronMeshService.refreshPlan()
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
            voltronMeshService.updateLocalTierState(
                fastTalkerReady = fastTalkerCoordinator.isReady,
                inklingMiniReady = true,
            )
            if (hbCfg.voltronMeshEnabled) voltronMeshService.startMesh()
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

        if (hbCfg.voltronMeshEnabled) voltronMeshService.startMesh()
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
                voltronMeshService.updateLocalTierState(
                    fastTalkerReady = true,
                    inklingMiniReady = runtimeCoordinator.isSessionReady,
                )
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
                        voltronMeshService.updateLocalTierState(
                            fastTalkerReady = fastReady,
                            inklingMiniReady = true,
                        )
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
                        fastReady -> "Array: $fastLabel · Voltron Peer Ready ($backendLabel)"
                        probeJson.contains("Adreno", ignoreCase = true) -> "Adreno Probe OK · Inference Pending"
                        probeJson.contains("vulkan", ignoreCase = true) -> "Vulkan Probe OK · Inference Pending"
                        else -> "Preview Shell · Engine Pending"
                    }
                    voltronMeshService.updateLocalTierState(
                        fastTalkerReady = fastReady,
                        inklingMiniReady = false,
                    )
                    _uiState.update {
                        it.copy(
                            showOnboarding = if (fastReady) false else it.showOnboarding,
                            isInferenceWired = false,
                            isPreviewShellMode = !fastReady,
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
        // Endpointing Pre-Warm (T = -600 ms -> 0 ms): on a 250 ms typing pause, warm Home Brain LAN KV prefix
        prewarmJob?.cancel()
        val trimmed = text.trim()
        val st = _uiState.value
        val homeUrl = st.homeBrainUrlInput.trim()
        if (trimmed.length >= 12 &&
            !st.isGenerating &&
            st.homeBrainReachable &&
            homeUrl.isNotBlank() &&
            homeBrainClient.isLocalLanUrl(homeUrl)
        ) {
            val conv = st.activeConversation
            val convId = conv?.id ?: "default"
            val historyMsgs = conv?.messages.orEmpty()
                .filterNot { it.text.startsWith("[UI Preview") || it.text.startsWith("[Native Inference Error]") }
                .map { m -> ChatWireMessage(role = if (m.role == ChatRole.USER) "user" else "assistant", content = m.text) }
            val modelHint = st.homeBrainModelId
            prewarmJob = viewModelScope.launch(Dispatchers.IO) {
                delay(250L)
                val pw = homeBrainClient.prewarmSession(
                    rawBaseUrl = homeUrl,
                    sessionId = convId,
                    messages = historyMsgs,
                    partialUserText = trimmed,
                    modelIdHint = modelHint,
                )
                if (pw.ok) {
                    lastPrewarmConvId = convId
                    lastPrewarmTimeMs = System.currentTimeMillis()
                    Log.i(
                        "HybridOrchestrator",
                        "endpoint_prewarm_ok conv=$convId chars=${trimmed.length} rtt_ms=${"%.1f".format(pw.rttMs)} cached_tok=${pw.cachedTokens}",
                    )
                }
            }
        }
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
        val vMesh = _uiState.value.voltronMeshEnabled
        viewModelScope.launch(Dispatchers.IO) {
            homeBrainConfigStore.save(HomeBrainConfig(baseUrl = url, routingMode = mode, voltronMeshEnabled = vMesh))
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
                homeBrainConfigStore.save(
                    HomeBrainConfig(
                        baseUrl = "",
                        routingMode = mode,
                        voltronMeshEnabled = _uiState.value.voltronMeshEnabled,
                    )
                )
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
            homeBrainConfigStore.save(
                HomeBrainConfig(
                    baseUrl = norm,
                    routingMode = mode,
                    voltronMeshEnabled = _uiState.value.voltronMeshEnabled,
                )
            )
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
            voltronMeshService.updateHomeBrainPeer(h.reachable, url, h.modelId)
        }
    }

    fun setVoltronMeshEnabled(enabled: Boolean) {
        val state = _uiState.value
        voltronMeshService.updateLocalTierState(
            fastTalkerReady = state.isFastTalkerReady || fastTalkerCoordinator.isReady,
            inklingMiniReady = state.isInferenceWired || runtimeCoordinator.isSessionReady,
            vulkanReady = true,
        )
        if (enabled) {
            voltronMeshService.startMesh()
        } else {
            voltronMeshService.stopMesh()
        }
        viewModelScope.launch(Dispatchers.IO) {
            homeBrainConfigStore.save(
                HomeBrainConfig(
                    baseUrl = state.homeBrainUrlInput,
                    routingMode = state.arrayRoutingMode,
                    voltronMeshEnabled = enabled,
                )
            )
        }
    }

    fun launchSmartViewCast() {
        voltronMeshService.openSmartViewOrCastSettings()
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

        val peerBrainCandidates = buildList {
            val primary = state.voltronPlan?.nodeForRole(VoltronRole.BRAIN_PRIMARY)
            if (primary != null &&
                primary.nodeId != voltronMeshService.localNodeId &&
                primary.hasInklingMini &&
                primary.hostAddress.isNotBlank() &&
                primary.port > 0
            ) {
                add(primary)
            }
            state.voltronPlan?.nodes
                .orEmpty()
                .filter {
                    it.nodeId != voltronMeshService.localNodeId &&
                        it.hasInklingMini &&
                        it.hostAddress.isNotBlank() &&
                        it.port > 0 &&
                        it.nodeId != primary?.nodeId
                }
                .sortedByDescending { VoltronRolePlanner.brainScore(it) }
                .forEach { add(it) }
        }
        val peerBrainNode = peerBrainCandidates.firstOrNull()
        val hasAnyLiveRuntime = (state.isInferenceWired && runtimeCoordinator.isSessionReady) ||
            fastTalkerCoordinator.isReady ||
            peerBrainNode != null ||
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
        val effectiveInklingAvailable = inklingAvailable || (peerBrainNode != null)
        val homeUrl = state.homeBrainUrlInput.trim()
        val homeAvailable = homeUrl.isNotBlank() && homeBrainClient.isLocalLanUrl(homeUrl)
        val useZeroFillerHybrid = homeAvailable &&
            fastAvailable &&
            (routingMode == ArrayRoutingMode.HOME_BRAIN || (routingMode == ArrayRoutingMode.AUTO && state.homeBrainReachable))
        val startWithHome = !useZeroFillerHybrid && routingMode == ArrayRoutingMode.HOME_BRAIN && homeAvailable
        val startWithFast = !useZeroFillerHybrid && !startWithHome &&
            ((routingMode == ArrayRoutingMode.AUTO && fastAvailable) ||
                (routingMode == ArrayRoutingMode.FAST_ONLY && fastAvailable) ||
                (!effectiveInklingAvailable && fastAvailable))
        val initialTierBadge = when {
            useZeroFillerHybrid -> "Hybrid"
            startWithHome -> "Home LAN"
            startWithFast -> "Fast 0.8B"
            !inklingAvailable && peerBrainNode != null -> "Voltron Brain"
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
        val maxNewTokens = (conv.thinkingMode.maxReasoningTokens + 1024).coerceIn(256, 2048)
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
            var fastPreviewText: String? = null
            val liveCopilotText = java.util.concurrent.atomic.AtomicReference<String?>(null)

            // Shared Read-Only Verified Ledger lookup (<2ms SQLite, strictly domain-scoped top 2-4 facts <= 2 KB).
            val ledgerRes = runCatching {
                verifiedLedgerStore.retrieveScopedFacts(
                    prompt = userMsg.text,
                    maxFacts = VerifiedLedgerStore.MAX_FACTS_HARD_CAP,
                    maxBytes = VerifiedLedgerStore.DEFAULT_MAX_BYTES,
                )
            }.getOrNull()
            val ledgerBlock = ledgerRes?.formattedBlock.orEmpty()
            if (ledgerRes != null && ledgerRes.facts.isNotEmpty()) {
                Log.i(
                    "VerifiedLedger",
                    "retrieve domain=${ledgerRes.domain} facts=${ledgerRes.facts.size} bytes=${ledgerRes.totalBytes} ms=${"%.2f".format(ledgerRes.lookupMs)}",
                )
            }

            fun commitHostWebFacts(query: String, sr: com.atlas3d.inkling.mobile.runtime.WebSearchResponse) {
                if (!sr.ok || sr.items.isEmpty()) return
                val domain = VerifiedLedgerStore.classifyDomain("$query ${userMsg.text}")
                sr.items.take(2).forEachIndexed { idx, item ->
                    val compact = "${item.title}: ${item.snippet}".trim().replace(Regex("\\s+"), " ").take(420)
                    if (compact.length >= 24) {
                        val key = "${query.lowercase().replace(Regex("[^a-z0-9]+"), "_").trim('_').take(48)}_$idx"
                        verifiedLedgerStore.commitVerifiedFact(
                            fact = VerifiedLedgerFact(
                                domain = domain,
                                factKey = key.ifBlank { "web_$idx" },
                                factText = compact,
                                confidence = 0.85,
                                verifierTag = "host_web_search_v1",
                                sourceModel = "host_web_search",
                            ),
                            writerRole = LedgerWriterRole.HOST_VERIFIER,
                        )
                    }
                }
            }

            fun startCopilotNarrator(brainLabel: String): CopilotThoughtNarrator? {
                if (!fastAvailable || conv.thinkingMode == ThinkingMode.OFF || cancelRequested.get()) return null
                return CopilotThoughtNarrator(
                    brainLabel = brainLabel,
                    userPrompt = userMsg.text,
                    verifiedLedgerBlock = ledgerBlock,
                    shouldCancelTurn = cancelRequested::get,
                    onCancelFastTalker = { fastTalkerCoordinator.cancel() },
                    runFastNarratorBeat = { narratorMsgs, shouldCancelBeat, onLiveBeat ->
                        val beatBuf = StringBuilder()
                        val res = runCatching {
                            fastTalkerCoordinator.generateChatStreamingWithTools(
                                messages = narratorMsgs,
                                toolsJson = "",
                                enableThinking = false,
                                reasoningBudgetTokens = 0,
                                maxNewTokens = 40,
                                temperature = 0.65f,
                                shouldCancel = shouldCancelBeat,
                            ) { _, cDelta, _ ->
                                if (cDelta.isNotEmpty()) {
                                    beatBuf.append(cDelta)
                                    onLiveBeat(beatBuf.toString())
                                }
                            }
                        }.getOrNull()
                        if (res != null && res.error.isBlank()) beatBuf.toString() else ""
                    },
                    onNarrationUpdate = { updatedNarration ->
                        liveCopilotText.set(updatedNarration)
                        updateStreamingMessage(
                            conversationId = conv.id,
                            messageId = assistantMsgId,
                            text = null,
                            thinkingSummary = null,
                            liveTokPerSec = null,
                            copilotNarration = updatedNarration,
                        )
                    },
                ).also { it.startAsync() }
            }

            // Ultra-fast (~1.5s) Tier 1 quick-take preview streamed while escalating to Tier 2/3,
            // so the user has a concise readable overview while the spinner stays active for Inkling.
            suspend fun generateFastQuickTakePreview(targetLabel: String) {
                if (!fastAvailable || cancelRequested.get() || !fastPreviewText.isNullOrBlank()) return
                val previewBuf = StringBuilder()
                val previewSys = buildString {
                    append(TinyArrayTools.buildFastPreviewSystemPrompt(todayIso, targetLabel))
                    if (webContextNotes.isNotEmpty()) {
                        append("\nGrounded web context:\n").append(webContextNotes.joinToString("\n"))
                    }
                }
                val previewMsgs = mutableListOf(ChatWireMessage(role = "system", content = previewSys))
                previewMsgs.addAll(rawHistoryMessages)
                val previewRes = runCatching {
                    fastTalkerCoordinator.generateChatStreamingWithTools(
                        messages = previewMsgs,
                        toolsJson = "",
                        enableThinking = false,
                        reasoningBudgetTokens = 0,
                        maxNewTokens = 72,
                        temperature = 0.45f,
                        shouldCancel = cancelRequested::get,
                    ) { _, cDelta, liveTokS ->
                        if (cDelta.isNotEmpty()) previewBuf.append(cDelta)
                        if (liveTokS > 0.0) lastLiveTokS = liveTokS
                        val cleanLive = TinyArrayTools.stripEscalationMetaProse(previewBuf.toString())
                        if (cleanLive.isNotEmpty()) {
                            updateStreamingMessage(
                                conversationId = conv.id,
                                messageId = assistantMsgId,
                                text = "",
                                thinkingSummary = "Fast 0.8B quick take · escalating to $targetLabel...",
                                liveTokPerSec = lastLiveTokS.takeIf { it > 0.0 },
                                fastPreview = cleanLive,
                            )
                        }
                    }
                }.getOrNull()
                if (previewRes != null && previewRes.error.isBlank()) {
                    totalGeneratedTokens += previewRes.generatedTokens
                    val cleaned = TinyArrayTools.stripTrailingRepetition(
                        TinyArrayTools.stripEscalationMetaProse(previewBuf.toString())
                    ).trim()
                    if (cleaned.isNotEmpty() && !TinyArrayTools.detectRepetitionLoop(cleaned)) {
                        fastPreviewText = cleaned
                        updateStreamingMessage(
                            conversationId = conv.id,
                            messageId = assistantMsgId,
                            text = "",
                            thinkingSummary = "Escalating to $targetLabel ($escalateReason)...",
                            liveTokPerSec = null,
                            fastPreview = cleaned,
                        )
                    }
                }
                if (fastPreviewText.isNullOrBlank() && webContextNotes.isNotEmpty()) {
                    val webPreview = TinyArrayTools.summarizeWebNotesForPreview(webContextNotes)
                    if (webPreview.isNotEmpty()) {
                        fastPreviewText = webPreview
                    }
                }
            }

            // ---- TIER 1: 0.8B Fast Talker (handles instant chat, fast web_search, and escalation triage) ----
            if (startWithFast) {
                val allowEscalateInkling = (routingMode == ArrayRoutingMode.AUTO) && effectiveInklingAvailable
                val allowEscalateHome = (routingMode == ArrayRoutingMode.AUTO) && homeAvailable
                val preRouteReason = if (allowEscalateInkling) {
                    TinyArrayTools.detectAutoEscalateToInklingReason(userMsg.text)
                } else {
                    null
                }
                if (preRouteReason != null) {
                    escalateTarget = "inkling"
                    escalateReason = preRouteReason
                    Log.i("InklingArray", "auto_escalate tier1->tier2 reason=\"$preRouteReason\"")
                    generateFastQuickTakePreview("Inkling-2-Mini")
                }
                val ftToolsRound1 = TinyArrayTools.buildToolsSchemaJson(
                    webSearchEnabled = webEnabled,
                    inklingAvailable = allowEscalateInkling,
                    homeBrainAvailable = allowEscalateHome,
                )
                // After Round 1 web_search, strip ONLY web_search — keep escalation tools active!
                val ftToolsRound2 = TinyArrayTools.buildToolsSchemaJson(
                    webSearchEnabled = false,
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

                val ftMaxRounds = if (escalateTarget != null) 0 else if (webEnabled || allowEscalateInkling || allowEscalateHome) 2 else 1

                for (round in 1..ftMaxRounds) {
                    if (cancelRequested.get()) {
                        lastRoundRes = lastRoundRes.copy(finishReason = "canceled")
                        break
                    }
                    // Round 1 with tools uses an 80-token reasoning budget at Off (~1.5s on 0.8B)
                    // so the tiny 0.8B reliably decides web_search / escalation without rambling;
                    // Round 2 (synthesizing live web results, with escalation tools still enabled)
                    // uses a 64-token budget at Off (~1.1s).
                    val roundToolsJson = if (round == 1) ftToolsRound1 else ftToolsRound2
                    val roundHasTools = roundToolsJson.isNotEmpty()
                    val roundIsToolSynthesis = (round > 1)
                    val roundEnableThinking = if (roundHasTools || roundIsToolSynthesis) true else (conv.thinkingMode != ThinkingMode.OFF)
                    val roundReasoningBudget = when {
                        !roundEnableThinking -> 0
                        conv.thinkingMode == ThinkingMode.OFF && roundIsToolSynthesis -> 64
                        conv.thinkingMode == ThinkingMode.OFF -> 80
                        conv.thinkingMode == ThinkingMode.LOW -> 192
                        else -> 384
                    }
                    // Qwen3.5-0.8B loops under pure greedy (temp=0.0); use mild non-zero temperature
                    // paired with native repeat/presence/DRY penalties (crisper on tool triage round).
                    val roundTemperature = if (round == 1 && roundHasTools) 0.35f else 0.55f
                    contentBuf.setLength(0)
                    val roundRes = runCatching {
                        fastTalkerCoordinator.generateChatStreamingWithTools(
                            messages = ftMessages,
                            toolsJson = roundToolsJson,
                            enableThinking = roundEnableThinking,
                            reasoningBudgetTokens = roundReasoningBudget,
                            maxNewTokens = maxNewTokens.coerceAtMost(768),
                            temperature = roundTemperature,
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
                                thinkingTrace = reasoningBuf.toString().takeIf { it.isNotBlank() },
                            )
                        }
                    }.getOrElse { ex ->
                        NativeGenerateResult(finishReason = "error", error = ex.message ?: "Fast Talker error")
                    }

                    lastRoundRes = roundRes
                    totalGeneratedTokens += roundRes.generatedTokens
                    if (round == 1) firstRoundReusedKv = roundRes.reusedKvTokens

                    val looped = roundRes.finishReason == "repetition_loop" ||
                        TinyArrayTools.detectRepetitionLoop(contentBuf.toString())
                    if (looped && !cancelRequested.get()) {
                        Log.w(
                            "InklingArray",
                            "fast_talker_repetition_guard finish=${roundRes.finishReason} gen=${roundRes.generatedTokens} escalate_inkling=$allowEscalateInkling escalate_home=$allowEscalateHome",
                        )
                        if (allowEscalateInkling) {
                            escalateTarget = "inkling"
                            escalateReason = "Fast 0.8B repetition guard"
                            contentBuf.setLength(0)
                            break
                        } else if (allowEscalateHome) {
                            escalateTarget = "home"
                            escalateReason = "Fast 0.8B repetition guard"
                            contentBuf.setLength(0)
                            break
                        } else {
                            val cleaned = TinyArrayTools.stripTrailingRepetition(contentBuf.toString())
                            contentBuf.setLength(0)
                            contentBuf.append(cleaned)
                            break
                        }
                    }

                    // Safety-net interceptor: if 0.8B narrates `escalate_to_inkling` / `escalate_to_home_brain`
                    // in prose with tool_calls=0, actually perform the handoff instead of dead-ending.
                    if (roundRes.error.isBlank() && !cancelRequested.get() && roundRes.toolCalls.isEmpty()) {
                        val proseEsc = TinyArrayTools.detectProseEscalationIntent(
                            text = contentBuf.toString(),
                            allowInkling = allowEscalateInkling,
                            allowHome = allowEscalateHome,
                        )
                        if (proseEsc != null) {
                            val (target, reason) = proseEsc
                            Log.w("InklingArray", "prose_escalate_intercept tier1->$target reason=\"$reason\"")
                            val usefulDraft = TinyArrayTools.stripEscalationMetaProse(contentBuf.toString())
                            fastPreviewText = usefulDraft.ifBlank {
                                TinyArrayTools.summarizeWebNotesForPreview(webContextNotes)
                            }.takeIf { it.isNotBlank() }
                            contentBuf.setLength(0)
                            escalateTarget = target
                            escalateReason = reason
                            if (fastPreviewText.isNullOrBlank()) {
                                generateFastQuickTakePreview(if (target == "home") "Home Brain" else "Inkling-2-Mini")
                            }
                            break
                        }
                    }

                    if (roundRes.error.isNotBlank() || cancelRequested.get() || roundRes.toolCalls.isEmpty()) {
                        break
                    }

                    val escHome = roundRes.toolCalls.firstOrNull { it.name == TinyArrayTools.TOOL_ESCALATE_HOME_BRAIN }
                    val escInk = roundRes.toolCalls.firstOrNull { it.name == TinyArrayTools.TOOL_ESCALATE_INKLING }
                    if (escHome != null && homeAvailable) {
                        escalateTarget = "home"
                        escalateReason = TinyArrayTools.extractReasonFromArguments(escHome.argumentsJson)
                        Log.i("InklingArray", "escalate tier1->tier3 reason=\"$escalateReason\"")
                        val usefulDraft = TinyArrayTools.stripEscalationMetaProse(contentBuf.toString())
                        fastPreviewText = usefulDraft.ifBlank {
                            TinyArrayTools.summarizeWebNotesForPreview(webContextNotes)
                        }.takeIf { it.isNotBlank() }
                        if (fastPreviewText.isNullOrBlank()) {
                            generateFastQuickTakePreview("Home Brain")
                        }
                        break
                    }
                    if (escInk != null && effectiveInklingAvailable) {
                        escalateTarget = "inkling"
                        escalateReason = TinyArrayTools.extractReasonFromArguments(escInk.argumentsJson)
                        Log.i("InklingArray", "escalate tier1->tier2 reason=\"$escalateReason\"")
                        val usefulDraft = TinyArrayTools.stripEscalationMetaProse(contentBuf.toString())
                        fastPreviewText = usefulDraft.ifBlank {
                            TinyArrayTools.summarizeWebNotesForPreview(webContextNotes)
                        }.takeIf { it.isNotBlank() }
                        if (fastPreviewText.isNullOrBlank()) {
                            generateFastQuickTakePreview(
                                if (inklingAvailable) "Inkling-2-Mini" else "Voltron (${peerBrainNode?.displayName ?: "Peer"})"
                            )
                        }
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
                            commitHostWebFacts(query, sr)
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
                lastLiveTokS = 0.0
                _uiState.update { it.copy(activeTierBadge = "Home LAN", liveTokensPerSec = null) }
                contentBuf.setLength(0)
                reasoningBuf.setLength(0)
                updateStreamingMessage(
                    conversationId = conv.id,
                    messageId = assistantMsgId,
                    text = "",
                    thinkingSummary = if (escalateReason.isNotBlank()) "Escalating to Home Brain LAN ($escalateReason)..." else "Streaming from Home Brain LAN...",
                    liveTokPerSec = null,
                    fastPreview = fastPreviewText,
                )
                val hbMessages = buildList {
                    if (webContextNotes.isNotEmpty() || ledgerBlock.isNotBlank()) {
                        val sys = buildString {
                            append("Today is ").append(todayIso).append(".")
                            if (ledgerBlock.isNotBlank()) append("\n").append(ledgerBlock)
                            if (webContextNotes.isNotEmpty()) append("\nGrounded web context:\n").append(webContextNotes.joinToString("\n"))
                        }
                        add(ChatWireMessage(role = "system", content = sys))
                    }
                    addAll(rawHistoryMessages)
                }
                val narrator = startCopilotNarrator("Home Desktop GPU")
                val hbRes = try {
                    homeBrainClient.streamChat(
                        rawBaseUrl = homeUrl,
                        messages = hbMessages,
                        thinkingMode = conv.thinkingMode,
                        modelIdHint = state.homeBrainModelId,
                        maxTokens = maxNewTokens,
                        shouldCancel = cancelRequested::get,
                    ) { rDelta, cDelta, liveTokS ->
                        if (rDelta.isNotEmpty()) {
                            reasoningBuf.append(rDelta)
                            narrator?.onReasoningDelta(rDelta)
                        }
                        if (cDelta.isNotEmpty()) {
                            narrator?.onAnswerTokenStarted()
                            contentBuf.append(cDelta)
                        }
                        if (liveTokS > 0.0) lastLiveTokS = liveTokS
                        updateStreamingMessage(
                            conversationId = conv.id,
                            messageId = assistantMsgId,
                            text = contentBuf.toString(),
                            thinkingSummary = "$finalTierTrail · ${buildLiveThinkingSummary(conv.thinkingMode, reasoningBuf.toString(), attachmentNote)}",
                            liveTokPerSec = lastLiveTokS.takeIf { it > 0.0 },
                            thinkingTrace = reasoningBuf.toString().takeIf { it.isNotBlank() },
                        )
                    }
                } finally {
                    narrator?.stopAndJoin()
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
            var hybridHandled = false

            // ---- STEP 1 ZERO-FILLER HYBRID ORCHESTRATOR (180 ms Race + Substantive Clause-1 + Prefix-Locked Continuation) ----
            if (useZeroFillerHybrid && !cancelRequested.get()) {
                val wasPrewarmed = (lastPrewarmConvId == conv.id) &&
                    (System.currentTimeMillis() - lastPrewarmTimeMs < 30_000L)
                val hbMessages = buildList {
                    val sys = buildString {
                        append("Today is ").append(todayIso)
                        append(". You are Atlas Inkling. If an assistant opening clause is provided, continue directly from the next word without repeating it.")
                        if (ledgerBlock.isNotBlank()) append("\n").append(ledgerBlock)
                    }
                    add(ChatWireMessage(role = "system", content = sys))
                    addAll(rawHistoryMessages)
                }
                var hybridNarrator: CopilotThoughtNarrator? = null
                val hRes = try {
                    ZeroFillerHybridOrchestrator.executeHybridTurn(
                        raceWindowMs = ZeroFillerHybridOrchestrator.DEFAULT_LAN_RACE_WINDOW_MS,
                        prewarmed = wasPrewarmed,
                        shouldCancel = cancelRequested::get,
                        runBrainStream = { assistantPrefix, cancelStream, registerAbortHook, onDelta ->
                            homeBrainClient.streamChat(
                                rawBaseUrl = homeUrl,
                                messages = hbMessages,
                                thinkingMode = conv.thinkingMode,
                                modelIdHint = state.homeBrainModelId,
                                maxTokens = maxNewTokens,
                                assistantPrefix = assistantPrefix,
                                sessionId = conv.id,
                                shouldCancel = cancelStream,
                                onRegisterAbortHook = registerAbortHook,
                                onDelta = onDelta,
                            )
                        },
                        runClause1FastTalker = { cancelClause1, onClause1Delta ->
                            val c1Msgs = buildList {
                                add(ChatWireMessage(role = "system", content = ZeroFillerHybridOrchestrator.buildClause1SystemPrompt(todayIso, ledgerBlock)))
                                addAll(rawHistoryMessages)
                            }
                            val c1Buf = StringBuilder()
                            val ftRes = fastTalkerCoordinator.generateChatStreamingWithTools(
                                messages = c1Msgs,
                                toolsJson = "",
                                enableThinking = false,
                                reasoningBudgetTokens = 0,
                                maxNewTokens = ZeroFillerHybridOrchestrator.CLAUSE1_MAX_TOKENS,
                                temperature = 0.35f,
                                shouldCancel = cancelClause1,
                            ) { _, cDelta, liveTokS ->
                                if (cDelta.isNotEmpty()) c1Buf.append(cDelta)
                                onClause1Delta(cDelta, liveTokS)
                            }
                            HybridClause1Result(
                                ok = ftRes.error.isBlank(),
                                text = c1Buf.toString(),
                                generatedTokens = ftRes.generatedTokens,
                                decodeTokPerSec = ftRes.decodeTokPerSec,
                                finishReason = ftRes.finishReason,
                                error = ftRes.error,
                            )
                        },
                        onUiUpdate = { visibleText, reasoningText, liveTokS, activeBadge, statusLine ->
                            if (liveTokS > 0.0) lastLiveTokS = liveTokS
                            _uiState.update { it.copy(activeTierBadge = activeBadge) }
                            updateStreamingMessage(
                                conversationId = conv.id,
                                messageId = assistantMsgId,
                                text = visibleText,
                                thinkingSummary = statusLine,
                                liveTokPerSec = liveTokS.takeIf { it > 0.0 },
                                thinkingTrace = reasoningText.takeIf { it.isNotBlank() },
                            )
                        },
                        onContinuationReasoningDelta = { rDelta ->
                            if (hybridNarrator == null) {
                                hybridNarrator = startCopilotNarrator("Home Desktop GPU")
                            }
                            hybridNarrator?.onReasoningDelta(rDelta)
                        },
                        onContinuationAnswerStarted = {
                            hybridNarrator?.onAnswerTokenStarted()
                        },
                    )
                } finally {
                    hybridNarrator?.stopAndJoin()
                }
                val t = hRes.telemetry
                Log.i(
                    "HybridOrchestrator",
                    "turn_done path=${t.path.wireLabel} prewarmed=${t.prewarmed} race_ms=${t.raceWindowMs} " +
                        "probe_ms=${"%.1f".format(t.brainProbeFirstContentMs)} clause1_ms=${"%.1f".format(t.clause1DoneMs - t.clause1StartMs)} " +
                        "clause1_tok=${t.clause1Tokens} clause1_words=${t.clause1Words} clause1_finish=${t.clause1FinishReason} " +
                        "modeled_tts_runway_ms=${t.modeledTtsRunwayMs} " +
                        "cont_req_ttft_ms=${"%.1f".format(t.continuationRequestTtftMs)} modeled_margin_ms=${t.modeledRunwayMarginMs} " +
                        "filler=${t.fillerDetected} overlap_stripped=${t.overlapStrippedChars} " +
                        "brain_tok=${t.brainCompletionTokens} brain_tok_s=${"%.1f".format(t.brainTokPerSec)} cached_tok=${t.cachedPromptTokens}",
                )
                if (hRes.ok) {
                    hybridHandled = true
                    contentBuf.setLength(0)
                    contentBuf.append(hRes.fullContent)
                    reasoningBuf.setLength(0)
                    reasoningBuf.append(hRes.reasoning)
                    totalGeneratedTokens += t.clause1Tokens + t.brainCompletionTokens
                    firstRoundReusedKv = t.cachedPromptTokens
                    finalHomeTtftMs = if (t.path == HybridTurnPath.FAST_PATH_DIRECT) t.brainProbeFirstContentMs else t.continuationRequestTtftMs
                    finalTierTrail = when (t.path) {
                        HybridTurnPath.FAST_PATH_DIRECT -> "Hybrid Direct -> Home LAN (${"%.0f".format(t.brainProbeFirstContentMs)}ms)"
                        HybridTurnPath.BRIDGE_CLAUSE1_PREFIX_LOCKED ->
                            "Hybrid Seamless · 0.8B Clause-1 (${t.clause1Words}w) -> Home LAN"
                        HybridTurnPath.FALLBACK_DIRECT_NO_CLAUSE1 -> "Hybrid Direct Fallback -> Home LAN"
                        HybridTurnPath.FALLBACK_LOCAL -> "Fast 0.8B"
                    }
                    lastRoundRes = NativeGenerateResult(
                        reusedKvTokens = t.cachedPromptTokens,
                        generatedTokens = t.clause1Tokens + t.brainCompletionTokens,
                        decodeTokPerSec = t.brainTokPerSec,
                        finishReason = hRes.finishReason,
                        backend = "hybrid-lan",
                        device = t.modelId,
                    )
                } else {
                    Log.w("HybridOrchestrator", "hybrid_fallback_local err=${hRes.error}")
                    // Fall back seamlessly to local Inkling / Voltron peer brain
                    if (effectiveInklingAvailable && !cancelRequested.get()) {
                        escalateTarget = "inkling"
                        escalateReason = "Home Brain offline fallback"
                    } else {
                        lastRoundRes = NativeGenerateResult(finishReason = "error", error = hRes.error)
                    }
                }
            }

            // Direct Home Brain mode (or Tier 1 direct escalation to Tier 3)
            if (!hybridHandled && !cancelRequested.get() && (startWithHome || escalateTarget == "home")) {
                runTier3HomeBrain(
                    trailPrefix = if (startWithFast) "Fast 0.8B" else "",
                    fallbackToInkling = true,
                )
            }

            // ---- TIER 2 (Voltron Peer Brain): Offload to discovered LAN peer's Inkling-2-Mini with automatic failover ----
            val runVoltronPeerBrain = !hybridHandled && !cancelRequested.get() &&
                !inklingAvailable &&
                peerBrainCandidates.isNotEmpty() &&
                ((!startWithFast && !startWithHome && !useZeroFillerHybrid) || escalateTarget == "inkling")
            if (runVoltronPeerBrain) {
                val peerMsgs = buildList {
                    if (webContextNotes.isNotEmpty() || ledgerBlock.isNotBlank()) {
                        val sys = buildString {
                            append("Today is ").append(todayIso).append(".")
                            if (ledgerBlock.isNotBlank()) append("\n").append(ledgerBlock)
                            if (webContextNotes.isNotEmpty()) append("\nGrounded web context:\n").append(webContextNotes.joinToString("\n"))
                        }
                        add(ChatWireMessage(role = "system", content = sys))
                    }
                    addAll(rawHistoryMessages)
                }
                var servedOk = false
                var lastPeerErr = ""
                for ((idx, candidatePeer) in peerBrainCandidates.withIndex()) {
                    if (cancelRequested.get()) break
                    val shortPeer = VoltronDeviceNames.shortTag(candidatePeer.displayName, candidatePeer.model)
                    val peerTag = "Voltron · $shortPeer"
                    finalTierTrail = if (startWithFast) "Fast 0.8B -> $peerTag" else peerTag
                    lastLiveTokS = 0.0
                    _uiState.update { it.copy(activeTierBadge = "Voltron · $shortPeer", liveTokensPerSec = null) }
                    contentBuf.setLength(0)
                    reasoningBuf.setLength(0)
                    val prefixLabel = if (idx == 0) "Voltron handoff" else "Voltron failover"
                    updateStreamingMessage(
                        conversationId = conv.id,
                        messageId = assistantMsgId,
                        text = "",
                        thinkingSummary = "$prefixLabel -> ${candidatePeer.displayName} ($escalateReason)...",
                        liveTokPerSec = null,
                        fastPreview = fastPreviewText,
                    )
                    val peerNarrator = startCopilotNarrator(candidatePeer.displayName)
                    val peerRes = try {
                        voltronMeshService.streamPeerBrainChat(
                            peer = candidatePeer,
                            messages = peerMsgs,
                            thinkingMode = conv.thinkingMode,
                            maxTokens = maxNewTokens,
                            shouldCancel = cancelRequested::get,
                        ) { rDelta, cDelta, liveTokS ->
                            if (rDelta.isNotEmpty()) {
                                reasoningBuf.append(rDelta)
                                peerNarrator?.onReasoningDelta(rDelta)
                            }
                            if (cDelta.isNotEmpty()) {
                                peerNarrator?.onAnswerTokenStarted()
                                contentBuf.append(cDelta)
                            }
                            if (liveTokS > 0.0) lastLiveTokS = liveTokS
                            updateStreamingMessage(
                                conversationId = conv.id,
                                messageId = assistantMsgId,
                                text = contentBuf.toString(),
                                thinkingSummary = "$finalTierTrail · ${buildLiveThinkingSummary(conv.thinkingMode, reasoningBuf.toString(), attachmentNote)}",
                                liveTokPerSec = lastLiveTokS.takeIf { it > 0.0 },
                                fastPreview = fastPreviewText,
                                thinkingTrace = reasoningBuf.toString().takeIf { it.isNotBlank() },
                            )
                        }
                    } finally {
                        peerNarrator?.stopAndJoin()
                    }
                    if (peerRes.ok) {
                        servedOk = true
                        totalGeneratedTokens += peerRes.generatedTokens
                        finalHomeTtftMs = peerRes.ttftMs
                        lastRoundRes = NativeGenerateResult(
                            generatedTokens = peerRes.generatedTokens,
                            decodeTokPerSec = peerRes.tokPerSec,
                            finishReason = peerRes.finishReason,
                            backend = "voltron-peer-lan",
                            device = peerRes.peerDisplayName,
                        )
                        break
                    } else {
                        lastPeerErr = peerRes.error
                        Log.w("VoltronArray", "voltron_peer_failover failed=${candidatePeer.displayName} err=$lastPeerErr")
                    }
                }
                if (!servedOk) {
                    lastRoundRes = NativeGenerateResult(finishReason = "error", error = lastPeerErr.ifBlank { "All Voltron peers failed" })
                }
            }

            // ---- TIER 2: On-Device Inkling-2-Mini (direct, escalated from Tier 1, or Home LAN offline fallback) ----
            val runInkling = !hybridHandled && !cancelRequested.get() &&
                inklingAvailable &&
                ((!startWithFast && !startWithHome && !useZeroFillerHybrid) || escalateTarget == "inkling")
            if (runInkling) {
                ranInkling = true
                finalTierTrail = if (startWithFast) "Fast 0.8B -> Inkling" else "Inkling"
                lastLiveTokS = 0.0
                _uiState.update { it.copy(activeTierBadge = "Inkling", liveTokensPerSec = null) }
                contentBuf.setLength(0)
                reasoningBuf.setLength(0)
                if (startWithFast) {
                    updateStreamingMessage(
                        conversationId = conv.id,
                        messageId = assistantMsgId,
                        text = "",
                        thinkingSummary = if (escalateReason.isNotBlank()) "Escalating to Inkling-2-Mini ($escalateReason)..." else "Handing off to Inkling-2-Mini...",
                        liveTokPerSec = null,
                        fastPreview = fastPreviewText,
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
                    if (allowTier2Web || webContextNotes.isNotEmpty() || allowTier2EscalateHome || ledgerBlock.isNotBlank()) {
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
                            if (ledgerBlock.isNotBlank()) {
                                append("\n").append(ledgerBlock)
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
                                thinkingTrace = reasoningBuf.toString().takeIf { it.isNotBlank() },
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
                            commitHostWebFacts(query, sr)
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
            if (_uiState.value.voltronMeshEnabled) {
                InklingInferenceService.updateStatus(appContext, "Voltron Mesh active · serving local LAN peers")
            } else {
                InklingInferenceService.stop(appContext)
            }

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
                val kvTag = when {
                    finalHomeTtftMs != null -> "TTFT ${"%.0f".format(finalHomeTtftMs)} ms"
                    ranInkling -> if (res.kvLastFull) "4-slot KV" else "8-slot KV"
                    else -> "RAM-resident"
                }
                val webPart = if (searchedQueries.isNotEmpty()) {
                    " · Web: \"${searchedQueries.joinToString("; ").take(64)}\""
                } else ""
                val ledgerPart = if (ledgerRes != null && ledgerRes.facts.isNotEmpty()) {
                    " · Ledger:${ledgerRes.domain}(${ledgerRes.facts.size})"
                } else ""
                val reportTokens = if (totalGeneratedTokens > 0) totalGeneratedTokens else res.generatedTokens
                "$finalTierTrail · ${conv.thinkingMode.label} · $reportTokens tok · reused $firstRoundReusedKv · $kvTag$ledgerPart$webPart$attachmentNote"
            }

            val savedCkptPath = if (!hasError && res.checkpointSaved && res.kvCursorPos > 0) {
                ckptFile.absolutePath
            } else {
                null
            }
            val savedCursorPos = if (savedCkptPath != null) res.kvCursorPos else 0
            val finalThinkingTrace = reasoningBuf.toString().trim().takeIf { it.isNotEmpty() }
            val finalCopilotNarration = liveCopilotText.get()?.trim()?.takeIf { it.isNotEmpty() }

            _uiState.update { current ->
                val targetConv = current.conversations.firstOrNull { it.id == conv.id } ?: startedConv
                val finalMessages = targetConv.messages.map { m ->
                    if (m.id == assistantMsgId) {
                        m.copy(
                            text = finalText,
                            thinkingSummary = finalSummary,
                            thinkingTrace = finalThinkingTrace ?: m.thinkingTrace,
                            copilotNarration = finalCopilotNarration ?: m.copilotNarration,
                            fastPreview = fastPreviewText?.takeIf { it.isNotBlank() },
                            timestampMs = System.currentTimeMillis(),
                        )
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
        val trimmed = reasoningText.trim()
        return if (trimmed.isNotEmpty()) {
            val words = trimmed.split(Regex("\\s+")).count { it.isNotEmpty() }
            "Thinking (${mode.label} · $words words)$attachmentNote"
        } else {
            "On-Device (${mode.label})$attachmentNote"
        }
    }

    private fun updateStreamingMessage(
        conversationId: String,
        messageId: String,
        text: String?,
        thinkingSummary: String?,
        liveTokPerSec: Double?,
        fastPreview: String? = null,
        thinkingTrace: String? = null,
        copilotNarration: String? = null,
    ) {
        _uiState.update { current ->
            val updatedList = current.conversations.map { c ->
                if (c.id != conversationId) c
                else c.copy(
                    messages = c.messages.map { m ->
                        if (m.id == messageId) {
                            m.copy(
                                text = text ?: m.text,
                                thinkingSummary = thinkingSummary ?: m.thinkingSummary,
                                thinkingTrace = thinkingTrace ?: m.thinkingTrace,
                                copilotNarration = copilotNarration ?: m.copilotNarration,
                                fastPreview = fastPreview ?: m.fastPreview,
                            )
                        } else {
                            m
                        }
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
        voltronMeshService.stopMesh()
        verifiedLedgerStore.close()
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
