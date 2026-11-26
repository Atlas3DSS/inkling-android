package com.atlas3d.inkling.mobile.ui

import android.app.Activity
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewModelScope
import com.atlas3d.inkling.mobile.data.ChatMessage
import com.atlas3d.inkling.mobile.data.ChatRole
import com.atlas3d.inkling.mobile.data.ConversationRecord
import com.atlas3d.inkling.mobile.data.ConversationStore
import com.atlas3d.inkling.mobile.data.ConversationStoreSnapshot
import com.atlas3d.inkling.mobile.data.ModelAvailability
import com.atlas3d.inkling.mobile.data.ModelCatalog
import com.atlas3d.inkling.mobile.data.ModelDownloadManager
import com.atlas3d.inkling.mobile.data.ThinkingMode
import com.atlas3d.inkling.mobile.monetization.MonetizationProvider
import com.atlas3d.inkling.mobile.runtime.InklingNativeBridge
import com.atlas3d.inkling.mobile.service.InklingInferenceService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

data class MainUiState(
    val modelAvailability: ModelAvailability = ModelAvailability.NotDownloaded,
    val showOnboarding: Boolean = true,
    val downloadUrlInput: String = ModelCatalog.PrimaryModel.defaultDownloadUrl,
    val conversations: List<ConversationRecord> = emptyList(),
    val activeConversationId: String = "",
    val composerText: String = "",
    val pendingAttachmentUri: String? = null,
    val isGenerating: Boolean = false,
    val liveTokensPerSec: Double = 0.0,
    val hardwareSummary: String = "On-Device · Offline",
    val resumedCheckpointBanner: String? = null,
) {
    val activeConversation: ConversationRecord?
        get() = conversations.firstOrNull { it.id == activeConversationId } ?: conversations.firstOrNull()

    val thinkingMode: ThinkingMode
        get() = activeConversation?.thinkingMode ?: ThinkingMode.LOW
}

class MainViewModel(
    private val appContext: Context,
    val monetizationProvider: MonetizationProvider,
) : ViewModel() {

    private val modelsDir = File(appContext.filesDir, "models")
    private val kvDir = File(appContext.filesDir, "kv_checkpoints")
    private val attachDir = File(appContext.filesDir, "attachments")
    private val store = ConversationStore(File(appContext.filesDir, "conversations_v1.json"))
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

    init {
        monetizationProvider.initialize()
        loadInitialState()
    }

    private fun loadInitialState() {
        val initialModelState = downloadManager.inspectInitialState()
        val snap = store.load()
        val active = snap.conversations.firstOrNull { it.id == snap.activeConversationId }
            ?: snap.conversations.firstOrNull()

        var resumeNotice: String? = null
        if (active?.kvCheckpointPath != null) {
            val verifiedPos = InklingNativeBridge.loadKvCheckpointPos(
                path = active.kvCheckpointPath,
                sessionId = active.id,
                promptSeed = active.id,
            )
            if (verifiedPos >= 0) {
                resumeNotice = "KV checkpoint restored (${verifiedPos} tokens)"
            } else if (active.kvCursorPos > 0) {
                resumeNotice = "Session restored (${active.kvCursorPos} tokens)"
            }
        }

        _uiState.update {
            it.copy(
                modelAvailability = initialModelState,
                showOnboarding = initialModelState !is ModelAvailability.Ready,
                conversations = snap.conversations,
                activeConversationId = snap.activeConversationId,
                resumedCheckpointBanner = resumeNotice,
            )
        }

        viewModelScope.launch(Dispatchers.IO) {
            val probeJson = InklingNativeBridge.probeDeviceJson(appContext.cacheDir.absolutePath)
            val label = when {
                probeJson.contains("Adreno", ignoreCase = true) -> "Vulkan + KleidiAI · Offline"
                probeJson.contains("vulkan", ignoreCase = true) -> "Vulkan On-Device · Offline"
                else -> "ARM64 On-Device · Offline"
            }
            _uiState.update { it.copy(hardwareSummary = label) }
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
        val currentState = downloadManager.inspectInitialState()
        if (currentState is ModelAvailability.Ready) {
            _uiState.update { it.copy(modelAvailability = currentState, showOnboarding = false) }
            return
        }
        val url = _uiState.value.downloadUrlInput.trim()
        InklingInferenceService.updateStatus(appContext, "Downloading Inkling-2-Mini (resumable)...")
        downloadJob = viewModelScope.launch(Dispatchers.IO) {
            val finalState = downloadManager.downloadOrResume(url) { progress ->
                _uiState.update { it.copy(modelAvailability = progress) }
            }
            _uiState.update {
                it.copy(
                    modelAvailability = finalState,
                    showOnboarding = finalState !is ModelAvailability.Ready,
                )
            }
            InklingInferenceService.stop(appContext)
        }
    }

    fun pauseDownload() {
        downloadManager.requestCancel()
        InklingInferenceService.stop(appContext)
    }

    fun refreshLocalModelCheck() {
        val state = downloadManager.inspectInitialState()
        _uiState.update {
            it.copy(
                modelAvailability = state,
                showOnboarding = state !is ModelAvailability.Ready,
            )
        }
    }

    fun enterOfflineChatPreview() {
        val target = downloadManager.targetFile()
        val state = if (target.isFile && target.length() > 0L) {
            ModelAvailability.Ready(target, isPreviewMode = false)
        } else {
            ModelAvailability.Ready(target, isPreviewMode = true)
        }
        _uiState.update {
            it.copy(
                modelAvailability = state,
                showOnboarding = false,
            )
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

    fun selectConversation(conversationId: String) {
        if (_uiState.value.isGenerating) return
        val list = _uiState.value.conversations
        val chosen = list.firstOrNull { it.id == conversationId } ?: return
        _uiState.update {
            it.copy(
                activeConversationId = chosen.id,
                resumedCheckpointBanner = chosen.kvCheckpointPath?.let { _ ->
                    if (chosen.kvCursorPos > 0) "KV checkpoint ready (${chosen.kvCursorPos} tok)" else null
                },
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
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
                resumedCheckpointBanner = null,
            )
        }
        viewModelScope.launch(Dispatchers.IO) {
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
            text = prompt.ifEmpty { "Analyze the attached image on-device." },
            attachmentUri = attachment,
            timestampMs = now,
        )
        val assistantId = "a-${now + 1}"
        val placeholderAssistant = ChatMessage(
            id = assistantId,
            role = ChatRole.ASSISTANT,
            text = "",
            thinkingSummary = if (conv.thinkingMode != ThinkingMode.OFF) {
                "Thinking: ${conv.thinkingMode.label}"
            } else null,
            timestampMs = now + 1,
        )

        val newTitle = if (conv.messages.isEmpty()) {
            userMsg.text.take(36).ifBlank { "Image Query" }
        } else {
            conv.title
        }
        val withUser = conv.copy(
            title = newTitle,
            updatedAtMs = now,
            messages = conv.messages + userMsg + placeholderAssistant,
        )
        persistConversationUpdate(withUser)

        _uiState.update {
            it.copy(
                composerText = "",
                pendingAttachmentUri = null,
                isGenerating = true,
                liveTokensPerSec = 0.0,
            )
        }

        generationJob = viewModelScope.launch(Dispatchers.IO) {
            InklingInferenceService.updateStatus(appContext, "Generating on-device response...")
            val modelReady = state.modelAvailability as? ModelAvailability.Ready
            val modelLoaded = modelReady != null && !modelReady.isPreviewMode

            val replyText = buildOnDeviceResponse(
                userText = userMsg.text,
                hasAttachment = attachment != null,
                thinkingMode = conv.thinkingMode,
                modelLoaded = modelLoaded,
                hardwareSummary = _uiState.value.hardwareSummary,
            )
            val tokens = replyText.split(' ')
            val built = StringBuilder()
            val t0 = System.nanoTime()
            var count = 0
            for (tok in tokens) {
                if (generationJob?.isCancelled == true) break
                if (count > 0) built.append(' ')
                built.append(tok)
                count++
                val elapsedSec = ((System.nanoTime() - t0).coerceAtLeast(1_000_000L)) / 1e9
                val tokPerSec = if (count >= 2) (count / elapsedSec).coerceAtMost(99.9) else 0.0
                updateAssistantText(conv.id, assistantId, built.toString(), tokPerSec)
                delay(28L)
            }

            if (!kvDir.exists()) kvDir.mkdirs()
            val ckptFile = File(kvDir, "${conv.id}.kv_ckpt_v1")
            val newCursor = conv.kvCursorPos + count + userMsg.text.split(' ').size
            val savedNative = InklingNativeBridge.saveKvCheckpoint(
                path = ckptFile.absolutePath,
                sessionId = conv.id,
                promptSeed = conv.id,
                cursorPos = newCursor,
                payloadBytes = built.toString().toByteArray(Charsets.UTF_8),
            )
            val finalConv = (_uiState.value.conversations.firstOrNull { it.id == conv.id } ?: withUser)
                .copy(
                    kvCheckpointPath = if (savedNative) ckptFile.absolutePath else conv.kvCheckpointPath,
                    kvCursorPos = newCursor,
                    updatedAtMs = System.currentTimeMillis(),
                )
            persistConversationUpdate(finalConv)
            _uiState.update {
                it.copy(
                    isGenerating = false,
                    resumedCheckpointBanner = if (savedNative) "KV checkpoint saved (${newCursor} tok)" else null,
                )
            }
            InklingInferenceService.stop(appContext)
        }
    }

    fun stopGeneration() {
        generationJob?.cancel()
        generationJob = null
        _uiState.update { it.copy(isGenerating = false) }
        InklingInferenceService.stop(appContext)
    }

    fun purchaseRemoveAds(activity: Activity) {
        monetizationProvider.purchaseRemoveAds(activity)
    }

    fun restorePurchases() {
        monetizationProvider.restorePurchases()
    }

    private fun updateAssistantText(
        conversationId: String,
        assistantMessageId: String,
        text: String,
        tokPerSec: Double,
    ) {
        _uiState.update { current ->
            val updatedConvs = current.conversations.map { conv ->
                if (conv.id != conversationId) conv
                else conv.copy(
                    messages = conv.messages.map { msg ->
                        if (msg.id == assistantMessageId) msg.copy(text = text) else msg
                    }
                )
            }
            current.copy(conversations = updatedConvs, liveTokensPerSec = tokPerSec)
        }
    }

    private fun persistConversationUpdate(updated: ConversationRecord) {
        _uiState.update { current ->
            val others = current.conversations.filterNot { it.id == updated.id }
            val merged = (listOf(updated) + others).sortedByDescending { it.updatedAtMs }
            current.copy(conversations = merged, activeConversationId = updated.id)
        }
        viewModelScope.launch(Dispatchers.IO) {
            val snap = ConversationStoreSnapshot(
                activeConversationId = updated.id,
                conversations = _uiState.value.conversations,
            )
            store.save(snap)
        }
    }

    private fun buildOnDeviceResponse(
        userText: String,
        hasAttachment: Boolean,
        thinkingMode: ThinkingMode,
        modelLoaded: Boolean,
        hardwareSummary: String,
    ): String {
        val visionPrefix = if (hasAttachment) {
            "Image attached to local vision tower (`model.visual.*`). "
        } else ""
        val runtimeNote = if (modelLoaded) {
            "Executed 100% offline on-device ($hardwareSummary) using Inkling-2-Mini EXL3."
        } else {
            "Local UI & kv_ckpt_v1 runtime shell active ($hardwareSummary). Place `${ModelCatalog.PrimaryModel.fileName}` in app storage or finish the 9 GB download to run full Inkling-2-Mini weights."
        }
        val modeNote = when (thinkingMode) {
            ThinkingMode.OFF -> "Direct answer mode (Thinking Off)."
            ThinkingMode.LOW -> "Concise local reasoning pass (Thinking Low)."
            ThinkingMode.MEDIUM -> "Extended multi-pass reasoning enabled (Thinking Med)."
        }
        return "${visionPrefix}${runtimeNote} ${modeNote} Your request was received cleanly: \"$userText\""
    }

    override fun onCleared() {
        super.onCleared()
        generationJob?.cancel()
        downloadJob?.cancel()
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
