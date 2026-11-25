#!/usr/bin/env bash
# Isolated Android SDK/NDK environment for inkling-android.
# Reuses rumbeard-android-tools JDK 17 and adb read-only; never mutates shared tools.

export INKLING_ANDROID_SDK="/home/orwel/.local/opt/inkling-android-sdk"
export ANDROID_HOME="$INKLING_ANDROID_SDK"
export ANDROID_SDK_ROOT="$INKLING_ANDROID_SDK"
export ANDROID_NDK_HOME="$INKLING_ANDROID_SDK/ndk/27.3.13750724"
export JAVA_HOME="/home/orwel/.local/share/rumbeard-android-tools/jdk-17.0.20.1+1"
export INKLING_ADB="/home/orwel/.local/bin/adb"

export PATH="$JAVA_HOME/bin:$INKLING_ANDROID_SDK/platform-tools:$INKLING_ANDROID_SDK/build-tools/36.0.0:$INKLING_ANDROID_SDK/cmake/3.31.6/bin:$PATH"
