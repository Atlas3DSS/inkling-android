plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.atlas3d.inkling.mobile"
    compileSdk = 36
    ndkVersion = "27.3.13750724"

    defaultConfig {
        applicationId = "com.atlas3d.inkling.mobile"
        minSdk = 31
        targetSdk = 36
        versionCode = 1
        versionName = "0.2.0"

        testInstrumentationRunner = "com.atlas3d.inkling.mobile.runtime.FastTalkerDecisionJniInstrumentation"

        ndk {
            abiFilters += "arm64-v8a"
        }

        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_STL=c++_static",
                    "-DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON",
                )
                cppFlags += "-std=c++20"
            }
        }
    }

    flavorDimensions += "distribution"
    productFlavors {
        create("oss") {
            dimension = "distribution"
            isDefault = true
            buildConfigField("String", "DISTRIBUTION_FLAVOR", "\"oss\"")
            buildConfigField("boolean", "AD_SUPPORTED", "false")
            buildConfigField("String", "ADMOB_BANNER_UNIT_ID", "\"\"")
        }
        create("play") {
            dimension = "distribution"
            buildConfigField("String", "DISTRIBUTION_FLAVOR", "\"play\"")
            buildConfigField("boolean", "AD_SUPPORTED", "true")
            // Sample Google AdMob Adaptive Banner test ID by default; override via Gradle property for release AAB.
            val admobAppId = (project.findProperty("ATLAS_ADMOB_APP_ID") as String?)
                ?: "ca-app-pub-3940256099942544~3347511713"
            val bannerUnitId = (project.findProperty("ATLAS_ADMOB_BANNER_UNIT_ID") as String?)
                ?: "ca-app-pub-3940256099942544/9214589741"
            manifestPlaceholders["admobAppId"] = admobAppId
            buildConfigField("String", "ADMOB_BANNER_UNIT_ID", "\"$bannerUnitId\"")
        }
    }

    buildTypes {
        debug {
            externalNativeBuild {
                cmake {
                    // Build native inference JNI with -O3 even in debug APKs so live on-device
                    // speed and SHA-256 verification match release throughput (avoids 6x -O0 penalty).
                    arguments += listOf("-DCMAKE_BUILD_TYPE=Release")
                }
            }
        }
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.31.6"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

val ossImplementation by configurations
val playImplementation by configurations

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2025.12.01")
    implementation(composeBom)

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.12.4")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.10.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.10.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.10.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")

    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.graphics:graphics-path:1.1.0")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    // On-device neural TTS worker (Kokoro-82M INT8 ONNX, Apache 2.0) for #914 Voltron Local Multimedia Studio.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.22.0")

    // Play Store distribution ONLY: AdMob banner + Play Billing USD 1.00 non-consumable IAP.
    // OSS builds receive zero Google Mobile Ads, Billing, or AD_ID dependencies.
    playImplementation("com.google.android.gms:play-services-ads:25.5.0")
    playImplementation("com.android.billingclient:billing-ktx:9.1.0")

    debugImplementation("androidx.compose.ui:ui-tooling")
    testImplementation("junit:junit:4.13.2")
}
