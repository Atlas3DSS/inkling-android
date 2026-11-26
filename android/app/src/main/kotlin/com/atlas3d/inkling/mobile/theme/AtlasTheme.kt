package com.atlas3d.inkling.mobile.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp

/**
 * Official Atlas 3DSS color palette (Atlas Brand Guide + agent-runbooks/atlas-brand.md).
 * Strictly uses system sans-serif typography — zero Aerologica or PersonalUse bundled fonts.
 */
object AtlasColors {
    val LimePrimary = Color(0xFF86C232)
    val LimeAlt = Color(0xFF82C232)
    val GreenDark = Color(0xFF446E19)
    val CharcoalDark = Color(0xFF222629)
    val DarkGrey = Color(0xFF686868)
    val BlueSteel = Color(0xFF556D79)
    val LightSurface = Color(0xFFF3F5F4)
    val LightGreyDivider = Color(0xFFE0E0E0)
    val TextPrimary = Color(0xFF25292B)
    val TextSecondary = Color(0xFF626B70)
    val CardWhite = Color(0xFFFFFFFF)
}

private val AtlasLightScheme = lightColorScheme(
    primary = AtlasColors.LimePrimary,
    onPrimary = AtlasColors.CharcoalDark,
    primaryContainer = AtlasColors.GreenDark,
    onPrimaryContainer = Color.White,
    secondary = AtlasColors.BlueSteel,
    onSecondary = Color.White,
    secondaryContainer = Color(0xFFE5ECEF),
    onSecondaryContainer = AtlasColors.CharcoalDark,
    tertiary = AtlasColors.DarkGrey,
    onTertiary = Color.White,
    background = AtlasColors.LightSurface,
    onBackground = AtlasColors.TextPrimary,
    surface = AtlasColors.CardWhite,
    onSurface = AtlasColors.TextPrimary,
    surfaceVariant = AtlasColors.LightSurface,
    onSurfaceVariant = AtlasColors.TextSecondary,
    outline = AtlasColors.LightGreyDivider,
)

private val AtlasTypography = Typography(
    headlineSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 22.sp,
        lineHeight = 28.sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp,
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 15.sp,
        lineHeight = 22.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 20.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp,
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 11.sp,
        lineHeight = 14.sp,
    ),
)

@Composable
fun AtlasInklingTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = AtlasLightScheme,
        typography = AtlasTypography,
        content = content,
    )
}
