package com.atlas3d.inkling.mobile.monetization

import android.app.Activity
import android.content.Context
import android.os.Handler
import android.os.Looper
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.android.billingclient.api.AcknowledgePurchaseParams
import com.android.billingclient.api.BillingClient
import com.android.billingclient.api.BillingClientStateListener
import com.android.billingclient.api.BillingFlowParams
import com.android.billingclient.api.BillingResult
import com.android.billingclient.api.PendingPurchasesParams
import com.android.billingclient.api.ProductDetails
import com.android.billingclient.api.Purchase
import com.android.billingclient.api.PurchasesUpdatedListener
import com.android.billingclient.api.QueryProductDetailsParams
import com.android.billingclient.api.QueryPurchasesParams
import com.atlas3d.inkling.mobile.BuildConfig
import com.google.android.gms.ads.AdRequest
import com.google.android.gms.ads.AdSize
import com.google.android.gms.ads.AdView
import com.google.android.gms.ads.MobileAds
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Google Play distribution monetization provider:
 * - Single unobtrusive bottom Adaptive Banner (never interstitials or popups).
 * - One-time non-consumable USD 1.00 "remove_ads_forever" IAP via BillingClient.
 */
class PlayMonetizationProvider(context: Context) : MonetizationProvider {
    private val appContext = context.applicationContext
    private val prefs = appContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
    private val mainHandler = Handler(Looper.getMainLooper())

    private val _adsRemoved = MutableStateFlow(prefs.getBoolean(KEY_ADS_REMOVED, false))
    private val _upgradePriceLabel = MutableStateFlow("$1.00")
    private val _billingStatusMessage = MutableStateFlow<String?>(null)

    override val isAdSupportedFlavor: Boolean = true
    override val adsRemoved: StateFlow<Boolean> = _adsRemoved.asStateFlow()
    override val upgradePriceLabel: StateFlow<String> = _upgradePriceLabel.asStateFlow()
    override val billingStatusMessage: StateFlow<String?> = _billingStatusMessage.asStateFlow()

    @Volatile
    private var cachedProductDetails: ProductDetails? = null
    @Volatile
    private var adsInitialized = false

    private val purchasesUpdatedListener = PurchasesUpdatedListener { billingResult, purchases ->
        when (billingResult.responseCode) {
            BillingClient.BillingResponseCode.OK -> {
                handlePurchases(purchases.orEmpty())
            }
            BillingClient.BillingResponseCode.USER_CANCELED -> {
                _billingStatusMessage.value = "Purchase canceled"
            }
            BillingClient.BillingResponseCode.ITEM_ALREADY_OWNED -> {
                setAdsRemoved(true, "Ad-free upgrade restored")
            }
            else -> {
                _billingStatusMessage.value = "Play Billing unavailable (${billingResult.responseCode})"
            }
        }
    }

    private val billingClient: BillingClient = BillingClient.newBuilder(appContext)
        .setListener(purchasesUpdatedListener)
        .enablePendingPurchases(
            PendingPurchasesParams.newBuilder()
                .enableOneTimeProducts()
                .build()
        )
        .build()

    override fun initialize() {
        if (!_adsRemoved.value && !adsInitialized) {
            adsInitialized = true
            MobileAds.initialize(appContext)
        }
        connectAndRefresh()
    }

    override fun onHostResumed() {
        if (billingClient.isReady) {
            queryActivePurchases()
        } else {
            connectAndRefresh()
        }
    }

    override fun purchaseRemoveAds(activity: Activity) {
        if (_adsRemoved.value) {
            _billingStatusMessage.value = "Ads already removed"
            return
        }
        if (!billingClient.isReady) {
            _billingStatusMessage.value = "Connecting to Google Play..."
            connectAndRefresh {
                mainHandler.post { launchBillingFlowInternal(activity) }
            }
            return
        }
        launchBillingFlowInternal(activity)
    }

    override fun restorePurchases() {
        if (!billingClient.isReady) {
            connectAndRefresh { queryActivePurchases(notifyIfEmpty = true) }
        } else {
            queryActivePurchases(notifyIfEmpty = true)
        }
    }

    override fun shutdown() {
        if (billingClient.isReady) {
            billingClient.endConnection()
        }
    }

    private fun connectAndRefresh(onConnected: (() -> Unit)? = null) {
        if (billingClient.isReady) {
            queryProductDetails()
            queryActivePurchases()
            onConnected?.invoke()
            return
        }
        billingClient.startConnection(object : BillingClientStateListener {
            override fun onBillingSetupFinished(result: BillingResult) {
                if (result.responseCode == BillingClient.BillingResponseCode.OK) {
                    queryProductDetails()
                    queryActivePurchases()
                    onConnected?.invoke()
                }
            }

            override fun onBillingServiceDisconnected() {
                // Reconnect lazily on next resume or purchase attempt.
            }
        })
    }

    private fun queryProductDetails(onLoaded: (() -> Unit)? = null) {
        val productList = listOf(
            QueryProductDetailsParams.Product.newBuilder()
                .setProductId(PRODUCT_REMOVE_ADS)
                .setProductType(BillingClient.ProductType.INAPP)
                .build()
        )
        val params = QueryProductDetailsParams.newBuilder()
            .setProductList(productList)
            .build()
        billingClient.queryProductDetailsAsync(params) { billingResult, queryResult ->
            if (billingResult.responseCode == BillingClient.BillingResponseCode.OK) {
                val details = queryResult.productDetailsList.firstOrNull()
                if (details != null) {
                    cachedProductDetails = details
                    details.oneTimePurchaseOfferDetails?.formattedPrice?.let { price ->
                        _upgradePriceLabel.value = price
                    }
                }
            }
            onLoaded?.invoke()
        }
    }

    private fun launchBillingFlowInternal(activity: Activity) {
        val existing = cachedProductDetails
        if (existing != null) {
            val productParams = BillingFlowParams.ProductDetailsParams.newBuilder()
                .setProductDetails(existing)
                .build()
            val flowParams = BillingFlowParams.newBuilder()
                .setProductDetailsParamsList(listOf(productParams))
                .build()
            billingClient.launchBillingFlow(activity, flowParams)
            return
        }
        queryProductDetails {
            val loaded = cachedProductDetails
            mainHandler.post {
                if (loaded == null) {
                    _billingStatusMessage.value = "Remove-ads product not yet published in Play Console"
                } else {
                    val productParams = BillingFlowParams.ProductDetailsParams.newBuilder()
                        .setProductDetails(loaded)
                        .build()
                    val flowParams = BillingFlowParams.newBuilder()
                        .setProductDetailsParamsList(listOf(productParams))
                        .build()
                    billingClient.launchBillingFlow(activity, flowParams)
                }
            }
        }
    }

    private fun queryActivePurchases(notifyIfEmpty: Boolean = false) {
        val params = QueryPurchasesParams.newBuilder()
            .setProductType(BillingClient.ProductType.INAPP)
            .build()
        billingClient.queryPurchasesAsync(params) { billingResult, purchases ->
            if (billingResult.responseCode == BillingClient.BillingResponseCode.OK) {
                val found = handlePurchases(purchases)
                if (!found && notifyIfEmpty) {
                    _billingStatusMessage.value = "No prior ad-free purchase found"
                }
            }
        }
    }

    private fun handlePurchases(purchases: List<Purchase>): Boolean {
        var unlocked = false
        for (purchase in purchases) {
            if (!purchase.products.contains(PRODUCT_REMOVE_ADS)) continue
            if (purchase.purchaseState == Purchase.PurchaseState.PURCHASED) {
                unlocked = true
                setAdsRemoved(true, "Ad-free unlocked forever")
                if (!purchase.isAcknowledged) {
                    val ackParams = AcknowledgePurchaseParams.newBuilder()
                        .setPurchaseToken(purchase.purchaseToken)
                        .build()
                    billingClient.acknowledgePurchase(ackParams) { }
                }
            } else if (purchase.purchaseState == Purchase.PurchaseState.PENDING) {
                _billingStatusMessage.value = "Purchase pending Play confirmation"
            }
        }
        return unlocked
    }

    private fun setAdsRemoved(removed: Boolean, statusMessage: String?) {
        prefs.edit().putBoolean(KEY_ADS_REMOVED, removed).apply()
        _adsRemoved.value = removed
        if (statusMessage != null) {
            _billingStatusMessage.value = statusMessage
        }
    }

    @Composable
    override fun BottomBannerSlot(modifier: Modifier) {
        val isRemoved by adsRemoved.collectAsState()
        val unitId = BuildConfig.ADMOB_BANNER_UNIT_ID
        if (isRemoved || unitId.isBlank()) return

        val context = LocalContext.current
        val lifecycleOwner = LocalLifecycleOwner.current
        val widthDp = LocalConfiguration.current.screenWidthDp.coerceAtLeast(320)

        val adView = remember(unitId, widthDp) {
            AdView(context).apply {
                adUnitId = unitId
                setAdSize(
                    AdSize.getCurrentOrientationAnchoredAdaptiveBannerAdSize(context, widthDp)
                )
                loadAd(AdRequest.Builder().build())
            }
        }

        DisposableEffect(lifecycleOwner, adView) {
            val observer = LifecycleEventObserver { _, event ->
                when (event) {
                    Lifecycle.Event.ON_RESUME -> adView.resume()
                    Lifecycle.Event.ON_PAUSE -> adView.pause()
                    Lifecycle.Event.ON_DESTROY -> adView.destroy()
                    else -> Unit
                }
            }
            lifecycleOwner.lifecycle.addObserver(observer)
            onDispose {
                lifecycleOwner.lifecycle.removeObserver(observer)
                adView.destroy()
            }
        }

        Box(
            modifier = modifier
                .fillMaxWidth()
                .background(Color(0xFFF3F5F4))
                .padding(vertical = 2.dp),
            contentAlignment = Alignment.Center,
        ) {
            AndroidView(
                modifier = Modifier.fillMaxWidth(),
                factory = { adView },
            )
        }
    }

    companion object {
        const val PRODUCT_REMOVE_ADS = "remove_ads_forever"
        private const val PREFS_NAME = "atlas_inkling_play_billing"
        private const val KEY_ADS_REMOVED = "ads_removed_forever"
    }
}
