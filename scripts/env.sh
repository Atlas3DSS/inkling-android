#!/usr/bin/env bash
# Isolated Android SDK/NDK environment template for inkling-android.
# Override ANDROID_SDK_ROOT, ANDROID_NDK_HOME, JAVA_HOME, or INKLING_ADB for your local workstation.

export INKLING_ANDROID_SDK="${INKLING_ANDROID_SDK:-${ANDROID_SDK_ROOT:-$HOME/Android/Sdk}}"
export ANDROID_HOME="$INKLING_ANDROID_SDK"
export ANDROID_SDK_ROOT="$INKLING_ANDROID_SDK"
export ANDROID_NDK_HOME="${ANDROID_NDK_HOME:-$INKLING_ANDROID_SDK/ndk/27.3.13750724}"
export JAVA_HOME="${JAVA_HOME:-/usr/lib/jvm/java-17-openjdk-amd64}"
export INKLING_ADB="${INKLING_ADB:-$(command -v adb || echo "$INKLING_ANDROID_SDK/platform-tools/adb")}"

export PATH="$JAVA_HOME/bin:$INKLING_ANDROID_SDK/platform-tools:$INKLING_ANDROID_SDK/build-tools/36.0.0:$INKLING_ANDROID_SDK/cmake/3.31.6/bin:$PATH"
