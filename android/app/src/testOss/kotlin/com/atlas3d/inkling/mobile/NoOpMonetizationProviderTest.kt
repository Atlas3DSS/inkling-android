package com.atlas3d.inkling.mobile

import com.atlas3d.inkling.mobile.monetization.NoOpMonetizationProvider
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class NoOpMonetizationProviderTest {

    @Test
    fun ossFlavorHasZeroAdsAndZeroBillingState() {
        val provider = NoOpMonetizationProvider()
        provider.initialize()
        provider.onHostResumed()
        provider.restorePurchases()
        assertFalse(provider.isAdSupportedFlavor)
        assertTrue(provider.adsRemoved.value)
        assertEquals("", provider.upgradePriceLabel.value)
        assertNull(provider.billingStatusMessage.value)
        provider.shutdown()
    }
}
