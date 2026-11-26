package com.atlas3d.inkling.mobile.ui

import android.app.Activity
import android.graphics.Bitmap
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Send
import androidx.compose.material.icons.outlined.Add
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Menu
import androidx.compose.material.icons.outlined.PhotoCamera
import androidx.compose.material.icons.outlined.PhotoLibrary
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.atlas3d.inkling.mobile.R
import com.atlas3d.inkling.mobile.data.ChatMessage
import com.atlas3d.inkling.mobile.data.ChatRole
import com.atlas3d.inkling.mobile.data.ThinkingMode
import com.atlas3d.inkling.mobile.monetization.MonetizationProvider
import com.atlas3d.inkling.mobile.theme.AtlasColors
import kotlinx.coroutines.launch
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ChatScreen(
    uiState: MainUiState,
    monetizationProvider: MonetizationProvider,
    onComposerChange: (String) -> Unit,
    onSend: () -> Unit,
    onStop: () -> Unit,
    onPickPhoto: (Uri?) -> Unit,
    onCaptureCameraBitmap: (Bitmap?) -> Unit,
    onClearAttachment: () -> Unit,
    onThinkingChange: (ThinkingMode) -> Unit,
    onSelectConversation: (String) -> Unit,
    onNewConversation: () -> Unit,
    onOpenModelSetup: () -> Unit,
    onPurchaseRemoveAds: (Activity) -> Unit,
    onRestorePurchases: () -> Unit,
) {
    val drawerState = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    val listState = rememberLazyListState()
    val context = LocalContext.current
    val activity = context as? Activity

    val adsRemoved by monetizationProvider.adsRemoved.collectAsState()
    val priceLabel by monetizationProvider.upgradePriceLabel.collectAsState()
    val billingStatus by monetizationProvider.billingStatusMessage.collectAsState()

    val photoPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        onPickPhoto(uri)
    }

    val cameraLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.TakePicturePreview()
    ) { bmp ->
        onCaptureCameraBitmap(bmp)
    }

    val messages = uiState.activeConversation?.messages.orEmpty()
    LaunchedEffect(messages.size, messages.lastOrNull()?.text?.length) {
        if (messages.isNotEmpty()) {
            listState.animateScrollToItem(messages.lastIndex)
        }
    }

    ModalNavigationDrawer(
        drawerState = drawerState,
        drawerContent = {
            ModalDrawerSheet(
                drawerContainerColor = AtlasColors.LightSurface,
                modifier = Modifier.widthIn(max = 310.dp),
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Image(
                            painter = painterResource(id = R.drawable.atlas_logo),
                            contentDescription = "Atlas Inkling",
                            modifier = Modifier.size(28.dp),
                        )
                        Text(
                            text = "Atlas Inkling",
                            style = MaterialTheme.typography.titleMedium,
                            color = AtlasColors.CharcoalDark,
                        )
                    }

                    Button(
                        onClick = {
                            onNewConversation()
                            scope.launch { drawerState.close() }
                        },
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = AtlasColors.LimePrimary,
                            contentColor = AtlasColors.CharcoalDark,
                        ),
                    ) {
                        Icon(Icons.Outlined.Add, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(modifier = Modifier.width(6.dp))
                        Text("New Conversation", fontWeight = FontWeight.SemiBold)
                    }

                    HorizontalDivider(color = AtlasColors.LightGreyDivider)

                    Text(
                        text = "Saved Chat Transcripts",
                        style = MaterialTheme.typography.labelMedium,
                        color = AtlasColors.TextSecondary,
                    )

                    LazyColumn(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth(),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        items(uiState.conversations, key = { it.id }) { conv ->
                            val selected = conv.id == uiState.activeConversationId
                            Surface(
                                color = if (selected) Color(0xFFE9F3D8) else AtlasColors.CardWhite,
                                shape = RoundedCornerShape(12.dp),
                                border = if (selected) BorderStroke(1.dp, AtlasColors.LimePrimary) else null,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .clickable {
                                        onSelectConversation(conv.id)
                                        scope.launch { drawerState.close() }
                                    },
                            ) {
                                Column(modifier = Modifier.padding(12.dp)) {
                                    Text(
                                        text = conv.title,
                                        style = MaterialTheme.typography.bodyMedium,
                                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis,
                                        color = AtlasColors.TextPrimary,
                                    )
                                    Text(
                                        text = "${conv.messages.size} msgs · Thinking: ${conv.thinkingMode.label}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = AtlasColors.TextSecondary,
                                    )
                                }
                            }
                        }
                    }

                    HorizontalDivider(color = AtlasColors.LightGreyDivider)

                    OutlinedButton(
                        onClick = {
                            scope.launch { drawerState.close() }
                            onOpenModelSetup()
                        },
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(12.dp),
                    ) {
                        Text("Model Storage & Setup")
                    }

                    if (monetizationProvider.isAdSupportedFlavor && !adsRemoved) {
                        Button(
                            onClick = { if (activity != null) onPurchaseRemoveAds(activity) },
                            modifier = Modifier.fillMaxWidth(),
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = AtlasColors.CharcoalDark,
                                contentColor = Color.White,
                            ),
                        ) {
                            Text("Remove Ads Forever — $priceLabel")
                        }
                        TextButton(
                            onClick = onRestorePurchases,
                            modifier = Modifier.align(Alignment.CenterHorizontally),
                        ) {
                            Text("Restore Purchase", color = AtlasColors.BlueSteel)
                        }
                        if (!billingStatus.isNullOrBlank()) {
                            Text(
                                text = billingStatus.orEmpty(),
                                style = MaterialTheme.typography.labelSmall,
                                color = AtlasColors.TextSecondary,
                            )
                        }
                    }
                }
            }
        }
    ) {
        Scaffold(
            containerColor = AtlasColors.LightSurface,
            topBar = {
                TopAppBar(
                    colors = TopAppBarDefaults.topAppBarColors(
                        containerColor = AtlasColors.CardWhite,
                        titleContentColor = AtlasColors.TextPrimary,
                    ),
                    navigationIcon = {
                        IconButton(onClick = { scope.launch { drawerState.open() } }) {
                            Icon(Icons.Outlined.Menu, contentDescription = "Conversations")
                        }
                    },
                    title = {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                        ) {
                            Image(
                                painter = painterResource(id = R.drawable.atlas_logo),
                                contentDescription = null,
                                modifier = Modifier.size(22.dp),
                            )
                            Text(
                                text = "Inkling",
                                style = MaterialTheme.typography.titleMedium,
                                color = AtlasColors.CharcoalDark,
                            )
                            val pillLabel = when {
                                uiState.isInferenceWired && (uiState.liveTokensPerSec ?: 0.0) > 0.0 -> {
                                    "${((uiState.liveTokensPerSec ?: 0.0) * 10.0).roundToInt() / 10.0} tok/s · On-Device"
                                }
                                uiState.isInferenceWired && uiState.isModelVerifiedReady -> "On-Device Ready"
                                else -> "UI Preview · Engine Pending"
                            }
                            StatusPill(
                                text = pillLabel,
                                isPreview = !uiState.isInferenceWired,
                            )
                        }
                    },
                    actions = {
                        IconButton(onClick = onNewConversation) {
                            Icon(Icons.Outlined.Add, contentDescription = "New Chat")
                        }
                    },
                )
            },
            bottomBar = {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(AtlasColors.CardWhite)
                        .imePadding(),
                ) {
                    HorizontalDivider(color = AtlasColors.LightGreyDivider)
                    ThinkingAndAttachmentRow(
                        thinkingMode = uiState.thinkingMode,
                        pendingAttachmentUri = uiState.pendingAttachmentUri,
                        onThinkingChange = onThinkingChange,
                        onClearAttachment = onClearAttachment,
                    )
                    ComposerBar(
                        text = uiState.composerText,
                        isGenerating = uiState.isGenerating,
                        onTextChange = onComposerChange,
                        onPickPhoto = {
                            photoPicker.launch(
                                PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                            )
                        },
                        onTakePhoto = { cameraLauncher.launch(null) },
                        onSend = onSend,
                        onStop = onStop,
                    )
                    // Single unobtrusive bottom banner on `play` free tier only (empty Unit on `oss`).
                    monetizationProvider.BottomBannerSlot(Modifier.fillMaxWidth())
                }
            },
        ) { innerPadding ->
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(innerPadding),
            ) {
                if (!uiState.isInferenceWired || !uiState.isModelVerifiedReady) {
                    Surface(
                        color = Color(0xFFE5ECEF),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(
                            text = "Preview shell — local EXL3/vision inference and model KV checkpoints are not wired yet.",
                            style = MaterialTheme.typography.labelSmall,
                            color = AtlasColors.CharcoalDark,
                            modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
                        )
                    }
                }

                if (messages.isEmpty()) {
                    EmptyChatPrompt(
                        hardwareSummary = uiState.hardwareSummary,
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth(),
                    )
                } else {
                    LazyColumn(
                        state = listState,
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxWidth(),
                        contentPadding = PaddingValues(horizontal = 14.dp, vertical = 12.dp),
                        verticalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        items(messages, key = { it.id }) { msg ->
                            MessageBubble(msg)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun StatusPill(text: String, isPreview: Boolean) {
    Surface(
        color = if (isPreview) Color(0xFFE5ECEF) else Color(0xFFE9F3D8),
        shape = RoundedCornerShape(999.dp),
    ) {
        Text(
            text = text,
            style = MaterialTheme.typography.labelSmall,
            color = if (isPreview) AtlasColors.BlueSteel else AtlasColors.GreenDark,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp),
        )
    }
}

@Composable
private fun EmptyChatPrompt(
    hardwareSummary: String,
    modifier: Modifier = Modifier,
) {
    Column(
        modifier = modifier.padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Image(
            painter = painterResource(id = R.drawable.atlas_logo),
            contentDescription = null,
            modifier = Modifier.size(44.dp),
        )
        Spacer(modifier = Modifier.height(12.dp))
        Text(
            text = "Atlas Inkling Composer",
            style = MaterialTheme.typography.headlineSmall,
            color = AtlasColors.CharcoalDark,
        )
        Spacer(modifier = Modifier.height(6.dp))
        Text(
            text = "$hardwareSummary · Compose a prompt or attach a photo.",
            style = MaterialTheme.typography.bodyMedium,
            color = AtlasColors.TextSecondary,
        )
    }
}

@Composable
private fun ThinkingAndAttachmentRow(
    thinkingMode: ThinkingMode,
    pendingAttachmentUri: String?,
    onThinkingChange: (ThinkingMode) -> Unit,
    onClearAttachment: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = 12.dp, vertical = 6.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Row(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(
                text = "Thinking",
                style = MaterialTheme.typography.labelMedium,
                color = AtlasColors.TextSecondary,
            )
            ThinkingMode.entries.forEach { mode ->
                val active = mode == thinkingMode
                Surface(
                    color = if (active) AtlasColors.LimePrimary else AtlasColors.LightSurface,
                    shape = RoundedCornerShape(999.dp),
                    modifier = Modifier.clickable { onThinkingChange(mode) },
                ) {
                    Text(
                        text = mode.label,
                        style = MaterialTheme.typography.labelSmall,
                        color = if (active) AtlasColors.CharcoalDark else AtlasColors.TextSecondary,
                        fontWeight = if (active) FontWeight.SemiBold else FontWeight.Normal,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                    )
                }
            }
        }

        if (pendingAttachmentUri != null) {
            Surface(
                color = Color(0xFFE5ECEF),
                shape = RoundedCornerShape(999.dp),
            ) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.padding(start = 10.dp, end = 4.dp, top = 2.dp, bottom = 2.dp),
                ) {
                    Text(
                        text = "Image attached",
                        style = MaterialTheme.typography.labelSmall,
                        color = AtlasColors.BlueSteel,
                    )
                    IconButton(onClick = onClearAttachment, modifier = Modifier.size(20.dp)) {
                        Icon(
                            Icons.Outlined.Close,
                            contentDescription = "Remove image",
                            modifier = Modifier.size(14.dp),
                            tint = AtlasColors.BlueSteel,
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun ComposerBar(
    text: String,
    isGenerating: Boolean,
    onTextChange: (String) -> Unit,
    onPickPhoto: () -> Unit,
    onTakePhoto: () -> Unit,
    onSend: () -> Unit,
    onStop: () -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(start = 8.dp, end = 10.dp, bottom = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        IconButton(onClick = onTakePhoto) {
            Icon(Icons.Outlined.PhotoCamera, contentDescription = "Camera", tint = AtlasColors.BlueSteel)
        }
        IconButton(onClick = onPickPhoto) {
            Icon(Icons.Outlined.PhotoLibrary, contentDescription = "Photo", tint = AtlasColors.BlueSteel)
        }
        OutlinedTextField(
            value = text,
            onValueChange = onTextChange,
            placeholder = { Text("Ask Inkling anything...") },
            maxLines = 4,
            shape = RoundedCornerShape(22.dp),
            colors = OutlinedTextFieldDefaults.colors(
                focusedBorderColor = AtlasColors.LimePrimary,
                unfocusedBorderColor = AtlasColors.LightGreyDivider,
                focusedContainerColor = AtlasColors.LightSurface,
                unfocusedContainerColor = AtlasColors.LightSurface,
            ),
            modifier = Modifier.weight(1f),
        )
        Spacer(modifier = Modifier.width(2.dp))
        Surface(
            color = if (isGenerating) AtlasColors.CharcoalDark else AtlasColors.LimePrimary,
            shape = CircleShape,
            modifier = Modifier.size(44.dp),
        ) {
            IconButton(onClick = if (isGenerating) onStop else onSend) {
                Icon(
                    imageVector = if (isGenerating) Icons.Outlined.Stop else Icons.AutoMirrored.Rounded.Send,
                    contentDescription = if (isGenerating) "Stop" else "Send",
                    tint = if (isGenerating) Color.White else AtlasColors.CharcoalDark,
                )
            }
        }
    }
}

@Composable
private fun MessageBubble(msg: ChatMessage) {
    val isUser = msg.role == ChatRole.USER
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = if (isUser) Arrangement.End else Arrangement.Start,
    ) {
        Surface(
            color = if (isUser) AtlasColors.CharcoalDark else AtlasColors.CardWhite,
            shape = RoundedCornerShape(
                topStart = 18.dp,
                topEnd = 18.dp,
                bottomStart = if (isUser) 18.dp else 4.dp,
                bottomEnd = if (isUser) 4.dp else 18.dp,
            ),
            border = if (isUser) null else BorderStroke(1.dp, AtlasColors.LightGreyDivider),
            modifier = Modifier.widthIn(max = 316.dp),
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 14.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                if (!msg.thinkingSummary.isNullOrBlank()) {
                    Text(
                        text = msg.thinkingSummary,
                        style = MaterialTheme.typography.labelSmall,
                        color = AtlasColors.BlueSteel,
                    )
                }
                if (!msg.attachmentUri.isNullOrBlank()) {
                    Text(
                        text = "[Photo attached]",
                        style = MaterialTheme.typography.labelSmall,
                        color = if (isUser) AtlasColors.LimePrimary else AtlasColors.BlueSteel,
                    )
                }
                Text(
                    text = msg.text.ifEmpty { "..." },
                    style = MaterialTheme.typography.bodyLarge,
                    color = if (isUser) Color.White else AtlasColors.TextPrimary,
                )
            }
        }
    }
}
