# Keep JNI native entry points invoked via System.loadLibrary("inkling_app_jni")
-keep class com.atlas3d.inkling.mobile.runtime.InklingNativeBridge { *; }
