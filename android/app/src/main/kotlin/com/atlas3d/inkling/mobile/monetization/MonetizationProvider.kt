package com.atlas3d.inkling.mobile.monetization

import android.app.Activity
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import kotlinx.coroutines.flow.StateFlow

/**
 * Flavor-isolated monetization abstraction.
 *
 * `oss` binds [NoOpMonetizationProvider] (always ad-free, zero Google Mobile Ads or Billing SDKs).
 * `play` binds PlayMonetizationProvider (1 unobtrusive bottom banner + USD 1.00 non-consumable IAP).
 */
interface MonetizationProvider {
    val isAdSupportedFlavor: Boolean
    val adsRemoved: StateFlow<Boolean>
    val upgradePriceLabel: StateFlow<String>
    val billingStatusMessage: StateFlow<String?>

    fun initialize()
    fun onHostResumed()
    fun purchaseRemoveAds(activity: Activity)
    fun restorePurchases()
    fun shutdown()

    @Composable
    fun BottomBannerSlot(modifier: Modifier)
}
