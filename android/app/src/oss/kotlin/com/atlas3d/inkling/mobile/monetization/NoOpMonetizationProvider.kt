package com.atlas3d.inkling.mobile.monetization

import android.app.Activity
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Pure ad-free implementation used by the open-source (`oss`) flavor.
 * Zero Google Play Billing, zero AdMob SDK, zero AD_ID permission.
 */
class NoOpMonetizationProvider : MonetizationProvider {
    private val _adsRemoved = MutableStateFlow(true)
    private val _upgradePriceLabel = MutableStateFlow("")
    private val _billingStatusMessage = MutableStateFlow<String?>(null)

    override val isAdSupportedFlavor: Boolean = false
    override val adsRemoved: StateFlow<Boolean> = _adsRemoved.asStateFlow()
    override val upgradePriceLabel: StateFlow<String> = _upgradePriceLabel.asStateFlow()
    override val billingStatusMessage: StateFlow<String?> = _billingStatusMessage.asStateFlow()

    override fun initialize() = Unit
    override fun onHostResumed() = Unit
    override fun purchaseRemoveAds(activity: Activity) = Unit
    override fun restorePurchases() = Unit
    override fun shutdown() = Unit

    @Composable
    override fun BottomBannerSlot(modifier: Modifier) = Unit
}
