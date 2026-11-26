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
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import java.io.File
import java.io.FileOutputStream

data class MainUiState(
    val modelAvailability: ModelAvailability = ModelAvailability.NotDownloaded,
    val showOnboarding: Boolean = true,
    val isPreviewShellMode: Boolean = true,
    val isInferenceWired: Boolean = false,
    val downloadUrlInput: String = ModelCatalog.PrimaryModel.defaultDownloadUrl,
    val conversations: List<ConversationRecord> = emptyList(),
    val activeConversationId: String = "",
    val composerText: String = "",
    val pendingAttachmentUri: String? = null,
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

    init {
        monetizationProvider.initialize()
        loadInitialState()
    }

    private fun loadInitialState() {
        val initialModelState = downloadManager.inspectInitialState()
        val snap = store.load()

        _uiState.update {
            it.copy(
                modelAvailability = initialModelState,
                showOnboarding = initialModelState !is ModelAvailability.Ready,
                isPreviewShellMode = initialModelState !is ModelAvailability.Ready || !it.isInferenceWired,
                conversations = snap.conversations,
                activeConversationId = snap.activeConversationId,
            )
        }

        viewModelScope.launch(Dispatchers.IO) {
            val probeJson = InklingNativeBridge.probeDeviceJson(appContext.cacheDir.absolutePath)
            val probeLabel = when {
                probeJson.contains("Adreno", ignoreCase = true) -> "Adreno Probe OK · Inference Pending"
                probeJson.contains("vulkan", ignoreCase = true) -> "Vulkan Probe OK · Inference Pending"
                else -> "Preview Shell · Engine Pending"
            }
            _uiState.update { it.copy(hardwareSummary = probeLabel) }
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
            _uiState.update {
                it.copy(
                    modelAvailability = currentState,
                    showOnboarding = false,
                    isPreviewShellMode = !it.isInferenceWired,
                )
            }
            return
        }
        val url = _uiState.value.downloadUrlInput.trim()
        InklingInferenceService.updateStatus(appContext, "Checking Atlas Inkling model artifact...")
        downloadJob = viewModelScope.launch(Dispatchers.IO) {
            val finalState = downloadManager.downloadOrResume(url) { progress ->
                _uiState.update { it.copy(modelAvailability = progress) }
            }
            _uiState.update {
                it.copy(
                    modelAvailability = finalState,
                    showOnboarding = finalState !is ModelAvailability.Ready,
                    isPreviewShellMode = finalState !is ModelAvailability.Ready || !it.isInferenceWired,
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
                isPreviewShellMode = state !is ModelAvailability.Ready || !it.isInferenceWired,
            )
        }
    }

    /**
     * Opens the chat composer explicitly in UI Preview mode without promoting
     * [MainUiState.modelAvailability] to [ModelAvailability.Ready].
     */
    fun enterOfflineChatPreview() {
        val verifiedState = downloadManager.inspectInitialState()
        _uiState.update {
            it.copy(
                modelAvailability = verifiedState,
                isPreviewShellMode = true,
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
        _uiState.update { it.copy(activeConversationId = chosen.id) }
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
            text = prompt.ifEmpty { "Photo attached (preview transcript)." },
            attachmentUri = attachment,
            timestampMs = now,
        )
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

        val newTitle = if (conv.messages.isEmpty()) {
            userMsg.text.take(36).ifBlank { "Preview Transcript" }
        } else {
            conv.title
        }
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
    }

    fun stopGeneration() {
        _uiState.update { it.copy(isGenerating = false, liveTokensPerSec = null) }
        InklingInferenceService.stop(appContext)
    }

    fun purchaseRemoveAds(activity: Activity) {
        monetizationProvider.purchaseRemoveAds(activity)
    }

    fun restorePurchases() {
        monetizationProvider.restorePurchases()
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
