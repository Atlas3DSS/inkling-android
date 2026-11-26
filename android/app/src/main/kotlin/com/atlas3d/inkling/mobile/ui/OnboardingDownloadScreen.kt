package com.atlas3d.inkling.mobile.ui

import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.res.painterResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.atlas3d.inkling.mobile.R
import com.atlas3d.inkling.mobile.data.ModelAvailability
import com.atlas3d.inkling.mobile.data.ModelCatalog
import com.atlas3d.inkling.mobile.theme.AtlasColors
import kotlin.math.roundToInt

@Composable
fun OnboardingDownloadScreen(
    availability: ModelAvailability,
    downloadUrl: String,
    isModelLoading: Boolean = false,
    loadStageLabel: String = "",
    loadProgressFraction: Float = 0f,
    hardwareSummary: String = "",
    modelLoadError: String? = null,
    onUrlChange: (String) -> Unit,
    onStartOrResume: () -> Unit,
    onPause: () -> Unit,
    onRefreshCheck: () -> Unit,
    onContinuePreview: () -> Unit,
) {
    var showMirrorField by remember { mutableStateOf(false) }
    val manifest = ModelCatalog.PrimaryExl3Manifest
    val hasPinnedCatalog = manifest.hasPinnedFiles()
    val isReady = availability is ModelAvailability.Ready

    Box(modifier = Modifier.fillMaxSize()) {
        Image(
            painter = painterResource(id = R.drawable.atlas_background),
            contentDescription = null,
            contentScale = ContentScale.Crop,
            modifier = Modifier.fillMaxSize(),
        )
        Box(
            modifier = Modifier
                .fillMaxSize()
                .background(Color(0xD9222629))
        )

        Column(
            modifier = Modifier
                .fillMaxSize()
                .systemBarsPadding()
                .padding(horizontal = 24.dp, vertical = 20.dp),
            verticalArrangement = Arrangement.SpaceBetween,
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Spacer(modifier = Modifier.height(12.dp))

            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Image(
                    painter = painterResource(id = R.drawable.atlas_logo_full),
                    contentDescription = "Atlas 3DSS",
                    contentScale = ContentScale.Fit,
                    modifier = Modifier
                        .fillMaxWidth(0.72f)
                        .height(84.dp),
                )
                Spacer(modifier = Modifier.height(14.dp))
                Surface(
                    color = Color(0x3386C232),
                    shape = RoundedCornerShape(20.dp),
                ) {
                    Text(
                        text = when {
                            isReady -> "100% On-Device · Ready Offline"
                            hasPinnedCatalog -> "100% On-Device · Zero Collection"
                            else -> "Atlas Inkling · Preview Shell"
                        },
                        color = AtlasColors.LimePrimary,
                        style = MaterialTheme.typography.labelMedium,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 6.dp),
                    )
                }
            }

            Card(
                shape = RoundedCornerShape(24.dp),
                colors = CardDefaults.cardColors(containerColor = AtlasColors.CardWhite),
                elevation = CardDefaults.cardElevation(defaultElevation = 8.dp),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(22.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Text(
                        text = manifest.displayName,
                        style = MaterialTheme.typography.headlineSmall,
                        color = AtlasColors.CharcoalDark,
                    )
                    Text(
                        text = manifest.quantSummary,
                        style = MaterialTheme.typography.bodyMedium,
                        color = AtlasColors.TextSecondary,
                    )

                    when (availability) {
                        is ModelAvailability.Ready -> {
                            Surface(
                                color = Color(0xFFE9F3D8),
                                shape = RoundedCornerShape(14.dp),
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Column(
                                    modifier = Modifier.padding(14.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                ) {
                                    Text(
                                        text = "Verified On-Device Checkpoint Ready",
                                        style = MaterialTheme.typography.titleMedium,
                                        color = AtlasColors.GreenDark,
                                    )
                                    Text(
                                        text = "${formatGiB(availability.verifiedBytes)} · SHA-256 ${availability.verifiedSha256Hex.take(12)}…",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = AtlasColors.CharcoalDark,
                                    )
                                    Text(
                                        text = availability.modelFile.name,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = AtlasColors.TextSecondary,
                                    )
                                }
                            }
                            Button(
                                onClick = onContinuePreview,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(50.dp),
                                shape = RoundedCornerShape(14.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = AtlasColors.LimePrimary,
                                    contentColor = AtlasColors.CharcoalDark,
                                ),
                            ) {
                                Text("Return to Chat", fontWeight = FontWeight.SemiBold)
                            }
                        }

                        is ModelAvailability.Downloading -> {
                            val pct = if (availability.totalBytes > 0L) {
                                (availability.downloadedBytes.toFloat() / availability.totalBytes.toFloat())
                                    .coerceIn(0f, 1f)
                            } else 0f
                            LinearProgressIndicator(
                                progress = { pct },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(8.dp),
                                color = AtlasColors.LimePrimary,
                                trackColor = AtlasColors.LightGreyDivider,
                            )
                            Text(
                                text = "Downloading ${formatGiB(availability.downloadedBytes)} / ${formatGiB(availability.totalBytes)} (${(pct * 100f).roundToInt()}%)",
                                style = MaterialTheme.typography.labelMedium,
                                color = AtlasColors.TextSecondary,
                            )
                            OutlinedButton(
                                onClick = onPause,
                                modifier = Modifier.fillMaxWidth(),
                                shape = RoundedCornerShape(14.dp),
                            ) {
                                Text("Pause Download")
                            }
                        }

                        is ModelAvailability.Verifying -> {
                            val clampedProgress = loadProgressFraction.coerceIn(0.02f, 1f)
                            LinearProgressIndicator(
                                progress = { clampedProgress },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(8.dp),
                                color = AtlasColors.LimePrimary,
                                trackColor = AtlasColors.LightGreyDivider,
                            )
                            Text(
                                text = when {
                                    loadStageLabel.isNotBlank() -> loadStageLabel
                                    isModelLoading -> "Loading Inkling-2-Mini on device..."
                                    else -> "Verifying pinned byte size & SHA-256 integrity..."
                                },
                                style = MaterialTheme.typography.labelMedium,
                                color = AtlasColors.GreenDark,
                            )
                            if (isModelLoading && hardwareSummary.isNotBlank()) {
                                Text(
                                    text = hardwareSummary,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = AtlasColors.TextSecondary,
                                )
                            }
                        }

                        is ModelAvailability.PartialResumeAvailable -> {
                            val pct = (availability.downloadedBytes.toFloat() /
                                availability.expectedBytes.coerceAtLeast(1L).toFloat()).coerceIn(0f, 1f)
                            LinearProgressIndicator(
                                progress = { pct },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(8.dp),
                                color = AtlasColors.LimePrimary,
                                trackColor = AtlasColors.LightGreyDivider,
                            )
                            Text(
                                text = "Paused at ${formatGiB(availability.downloadedBytes)} — tap once to resume cleanly.",
                                style = MaterialTheme.typography.labelMedium,
                                color = AtlasColors.TextSecondary,
                            )
                            Button(
                                onClick = onStartOrResume,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(50.dp),
                                shape = RoundedCornerShape(14.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = AtlasColors.LimePrimary,
                                    contentColor = AtlasColors.CharcoalDark,
                                ),
                            ) {
                                Text("Resume Download", fontWeight = FontWeight.SemiBold)
                            }
                        }

                        is ModelAvailability.Error -> {
                            Text(
                                text = availability.message,
                                style = MaterialTheme.typography.bodyMedium,
                                color = Color(0xFFB3261E),
                            )
                            if (showMirrorField || downloadUrl.isNotBlank()) {
                                OutlinedTextField(
                                    value = downloadUrl,
                                    onValueChange = onUrlChange,
                                    singleLine = true,
                                    label = { Text("Checkpoint Base URL (LAN / Companion / Mirror)") },
                                    modifier = Modifier.fillMaxWidth(),
                                )
                            }
                            Button(
                                onClick = {
                                    if (modelLoadError != null) {
                                        onRefreshCheck()
                                    } else {
                                        if (downloadUrl.isBlank()) {
                                            showMirrorField = true
                                        }
                                        onStartOrResume()
                                    }
                                },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(50.dp),
                                shape = RoundedCornerShape(14.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = AtlasColors.LimePrimary,
                                    contentColor = AtlasColors.CharcoalDark,
                                ),
                            ) {
                                Text(
                                    text = when {
                                        modelLoadError != null -> "Retry Model Load"
                                        availability.downloadedBytes > 0L -> "Verify / Resume 7-File Pack"
                                        else -> "Download 7-File Pack (9.6 GB)"
                                    },
                                    fontWeight = FontWeight.SemiBold,
                                )
                            }
                        }

                        else -> {
                            if (showMirrorField || downloadUrl.isNotBlank()) {
                                OutlinedTextField(
                                    value = downloadUrl,
                                    onValueChange = onUrlChange,
                                    singleLine = true,
                                    label = { Text("Checkpoint Base URL (LAN / Companion / Mirror)") },
                                    modifier = Modifier.fillMaxWidth(),
                                )
                            } else {
                                Text(
                                    text = "7 pinned files (${formatGiB(manifest.totalExpectedBytes)}). Enter a local LAN / Companion Host / mirror base URL or sideload the checkpoint folder.",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = AtlasColors.TextSecondary,
                                )
                            }
                            Button(
                                onClick = {
                                    if (downloadUrl.isBlank()) {
                                        showMirrorField = true
                                    } else {
                                        onStartOrResume()
                                    }
                                },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(50.dp),
                                shape = RoundedCornerShape(14.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = AtlasColors.LimePrimary,
                                    contentColor = AtlasColors.CharcoalDark,
                                ),
                            ) {
                                Text(
                                    text = if (downloadUrl.isBlank()) "Enter Base URL to Download (9.6 GB)" else "Download & Verify 7-File Pack",
                                    fontWeight = FontWeight.SemiBold,
                                )
                            }
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        TextButton(onClick = { showMirrorField = !showMirrorField }) {
                            Text(if (showMirrorField) "Hide URL" else "Mirror URL")
                        }
                        TextButton(onClick = onRefreshCheck) {
                            Text("Verify Local")
                        }
                        TextButton(onClick = onContinuePreview) {
                            Text(
                                text = if (isReady) "Back to Chat" else "UI Preview",
                                color = AtlasColors.GreenDark,
                            )
                        }
                    }
                }
            }

            Text(
                text = "Atlas 3DSS Inkling · 7-file SHA-256 pinned · Zero data collection",
                style = MaterialTheme.typography.labelSmall,
                color = Color(0xFFB8C0C4),
            )
        }
    }
}

private fun formatGiB(bytes: Long): String {
    val gb = bytes.toDouble() / 1_000_000_000.0
    return if (gb >= 0.1) {
        val tenths = (gb * 10.0).roundToInt() / 10.0
        "$tenths GB"
    } else {
        val mb = (bytes.toDouble() / 1_000_000.0).roundToInt()
        "$mb MB"
    }
}
