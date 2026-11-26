package com.atlas3d.inkling.mobile.monetization

import android.content.Context

object MonetizationProviderFactory {
    fun create(context: Context): MonetizationProvider =
        PlayMonetizationProvider(context.applicationContext)
}
