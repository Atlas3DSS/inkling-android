package com.atlas3d.inkling.probe

object NativeProbe {
    init {
        System.loadLibrary("inkling_probe_jni")
    }

    external fun nativeRunProbeJson(workDir: String, ufsMb: Int): String
    external fun nativeRunContractSelfTestsJson(workDir: String): String
    external fun nativeWriteDeathTestCheckpoint(ckptPath: String, seed: Long): Boolean
    external fun nativeVerifyDeathTestCheckpoint(ckptPath: String, seed: Long): Boolean
}
