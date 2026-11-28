package com.atlas3d.inkling.mobile.ui

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import com.atlas3d.inkling.mobile.monetization.MonetizationProviderFactory
import com.atlas3d.inkling.mobile.theme.AtlasInklingTheme

class MainActivity : ComponentActivity() {
    private val viewModel: MainViewModel by viewModels {
        MainViewModel.Factory(
            appContext = applicationContext,
            monetizationProvider = MonetizationProviderFactory.create(applicationContext),
        )
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            AtlasInklingTheme {
                val uiState by viewModel.uiState.collectAsState()
                if (uiState.showOnboarding) {
                    OnboardingDownloadScreen(
                        availability = uiState.modelAvailability,
                        downloadUrl = uiState.downloadUrlInput,
                        isModelLoading = uiState.isModelLoading,
                        loadStageLabel = uiState.loadStageLabel,
                        loadProgressFraction = uiState.loadProgressFraction,
                        hardwareSummary = uiState.hardwareSummary,
                        modelLoadError = uiState.modelLoadError,
                        onUrlChange = viewModel::updateDownloadUrl,
                        onStartOrResume = viewModel::startOrResumeModelDownload,
                        onPause = viewModel::pauseDownload,
                        onRefreshCheck = viewModel::refreshLocalModelCheck,
                        onContinuePreview = viewModel::enterOfflineChatPreview,
                    )
                } else {
                    ChatScreen(
                        uiState = uiState,
                        monetizationProvider = viewModel.monetizationProvider,
                        onComposerChange = viewModel::updateComposerText,
                        onSend = viewModel::sendMessage,
                        onStop = viewModel::stopGeneration,
                        onPickPhoto = viewModel::attachGalleryUri,
                        onCaptureCameraBitmap = viewModel::attachCameraBitmap,
                        onClearAttachment = viewModel::clearAttachment,
                        onThinkingChange = viewModel::setThinkingMode,
                        onToggleWebSearch = viewModel::setWebSearchEnabled,
                        onArrayModeChange = viewModel::setArrayRoutingMode,
                        onHomeBrainUrlChange = viewModel::updateHomeBrainUrlInput,
                        onSaveAndTestHomeBrain = viewModel::saveAndTestHomeBrainUrl,
                        onToggleVoltronMesh = viewModel::setVoltronMeshEnabled,
                        onOpenSmartViewCast = viewModel::launchSmartViewCast,
                        onSelectConversation = viewModel::selectConversation,
                        onNewConversation = viewModel::createNewConversation,
                        onOpenModelSetup = viewModel::reopenModelSetup,
                        onPurchaseRemoveAds = viewModel::purchaseRemoveAds,
                        onRestorePurchases = viewModel::restorePurchases,
                    )
                }
            }
        }
    }

    override fun onResume() {
        super.onResume()
        viewModel.onHostResumed()
    }
}
