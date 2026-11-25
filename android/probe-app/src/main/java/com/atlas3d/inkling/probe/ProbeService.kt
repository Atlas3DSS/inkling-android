package com.atlas3d.inkling.probe

import android.app.ActivityManager
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.ServiceInfo
import android.os.BatteryManager
import android.os.Binder
import android.os.Build
import android.os.Debug
import android.os.IBinder
import android.os.PowerManager
import android.os.SystemClock
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.min

class ProbeService : Service() {

    inner class LocalBinder : Binder() {
        fun getService(): ProbeService = this@ProbeService
    }

    private val binder = LocalBinder()
    private val cancelFlag = AtomicBoolean(false)
    private val runningFlag = AtomicBoolean(false)
    private val trimLock = Any()
    private val trimEvents = mutableListOf<JSONObject>()

    @Volatile
    private var workerThread: Thread? = null

    override fun onCreate() {
        super.onCreate()
        ensureChannel()
    }

    override fun onBind(intent: Intent?): IBinder = binder

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STAY_ALIVE) {
            promoteForeground("Inkling G0b death-test FGS active")
        }
        return START_NOT_STICKY
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        val ev = JSONObject().apply {
            put("ts_ms", System.currentTimeMillis())
            put("level", level)
        }
        synchronized(trimLock) {
            trimEvents.add(ev)
            if (trimEvents.size > 64) trimEvents.removeAt(0)
        }
    }

    override fun onDestroy() {
        cancelActiveRun()
        super.onDestroy()
    }

    fun isRunning(): Boolean = runningFlag.get()

    fun cancelActiveRun() {
        cancelFlag.set(true)
        val t = workerThread
        if (t != null && t !== Thread.currentThread()) {
            t.interrupt()
            try {
                t.join(5000)
            } catch (_: InterruptedException) {
            }
        }
    }

    fun getTrimEvents(): JSONArray {
        val arr = JSONArray()
        synchronized(trimLock) {
            for (ev in trimEvents) arr.put(ev)
        }
        return arr
    }

    fun runBoundTaskAsync(
        mode: String,
        thermalSec: Int,
        ufsMb: Int,
        onProgress: (String) -> Unit,
        onComplete: (JSONObject) -> Unit
    ) {
        cancelActiveRun()
        cancelFlag.set(false)
        runningFlag.set(true)

        val thread = Thread({
            val fgsStatus = promoteForeground("Inkling G0b ($mode)")
            val pm = getSystemService(POWER_SERVICE) as PowerManager
            val wl = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "inkling:g0b_probe")
            wl.acquire(30L * 60L * 1000L)
            val result = JSONObject()
            result.put("mode", mode)
            result.put("uid", android.os.Process.myUid())
            result.put("pid", android.os.Process.myPid())
            result.put("package", packageName)
            result.put("fgs_type", "specialUse")
            result.put("fgs_promoted", fgsStatus.first)
            if (fgsStatus.second.isNotEmpty()) result.put("fgs_error", fgsStatus.second)
            result.put("started_ts_ms", System.currentTimeMillis())

            try {
                when (mode) {
                    "selftest" -> {
                        onProgress("Running native contract self-tests...")
                        val stJson = JSONObject(
                            NativeProbe.nativeRunContractSelfTestsJson(filesDir.absolutePath)
                        )
                        result.put("contract_self_tests", stJson)
                        result.put("ok", stJson.optInt("total_failed", 1) == 0)
                    }
                    "death_prepare" -> {
                        val ckpt = File(filesDir, "g0b_death_ckpt.inkv").absolutePath
                        val ok = NativeProbe.nativeWriteDeathTestCheckpoint(ckpt, 20261125L)
                        result.put("ckpt_path", ckpt)
                        result.put("death_prepared", ok)
                        result.put("ok", ok)
                        onProgress("Death-test checkpoint written; service active for am kill/SIGKILL.")
                    }
                    "death_verify" -> {
                        val ckpt = File(filesDir, "g0b_death_ckpt.inkv").absolutePath
                        val ok = NativeProbe.nativeVerifyDeathTestCheckpoint(ckpt, 20261125L)
                        result.put("ckpt_path", ckpt)
                        result.put("death_recovered", ok)
                        result.put("ok", ok)
                        onProgress("Death-test recovery verified=$ok")
                    }
                    "cancel_test" -> {
                        onProgress("Starting cancellable thermal run...")
                        val cancelThread = Thread({
                            Thread.sleep(1500)
                            cancelFlag.set(true)
                        }, "InklingCancelTrigger")
                        cancelThread.start()
                        val thermalJson = runSustainedThermalAndUfs(60, ufsMb, onProgress)
                        cancelThread.join(3000)
                        val wasCancelled = thermalJson.optBoolean("cancelled", false)
                        result.put("thermal", thermalJson)
                        result.put("ok", wasCancelled)
                    }
                    else -> {
                        onProgress("Running app-UID native hardware/Vulkan/UFS probe...")
                        val nativeProbe = JSONObject(
                            NativeProbe.nativeRunProbeJson(filesDir.absolutePath, ufsMb)
                        )
                        onProgress("Running native contract self-tests...")
                        val selfTests = JSONObject(
                            NativeProbe.nativeRunContractSelfTestsJson(filesDir.absolutePath)
                        )
                        onProgress("Running sustained thermal/UFS loop (${thermalSec}s)...")
                        val thermal = runSustainedThermalAndUfs(thermalSec, ufsMb, onProgress)

                        result.put("native_probe", nativeProbe)
                        result.put("contract_self_tests", selfTests)
                        result.put("thermal", thermal)
                        result.put("memory_after", captureAndroidMemory())
                        result.put("trim_events", getTrimEvents())

                        val testsOk = selfTests.optInt("total_failed", 1) == 0
                        val thermalOk = !thermal.optBoolean("cancelled", false)
                        result.put("ok", testsOk && thermalOk)
                    }
                }
            } catch (t: Throwable) {
                result.put("ok", false)
                result.put("exception", t.toString())
            } finally {
                result.put("finished_ts_ms", System.currentTimeMillis())
                result.put("cancelled", cancelFlag.get())
                runningFlag.set(false)
                if (wl.isHeld) {
                    try {
                        wl.release()
                    } catch (_: Throwable) {
                    }
                }
                if (mode != "death_prepare") {
                    stopForeground(STOP_FOREGROUND_REMOVE)
                }
            }
            onComplete(result)
        }, "InklingProbeWorker")

        workerThread = thread
        thread.start()
    }

    private fun runSustainedThermalAndUfs(
        durationSec: Int,
        ufsMb: Int,
        onProgress: (String) -> Unit
    ): JSONObject {
        val out = JSONObject()
        val samples = JSONArray()
        val tempFile = File(filesDir, ".g0b_thermal_ufs.bin")
        val fileBytes = (ufsMb.coerceAtLeast(1).toLong()) * 1024L * 1024L
        val buf = ByteArray(256 * 1024)
        for (i in buf.indices) buf[i] = ((i * 73 + 11) and 0xff).toByte()

        try {
            RandomAccessFile(tempFile, "rw").use { raf ->
                raf.setLength(fileBytes)
                var w = 0L
                while (w < fileBytes && !cancelFlag.get()) {
                    val chunk = min(buf.size.toLong(), fileBytes - w).toInt()
                    raf.write(buf, 0, chunk)
                    w += chunk
                }
                raf.fd.sync()
            }

            val t0 = SystemClock.elapsedRealtime()
            val endMs = t0 + durationSec.coerceAtLeast(1) * 1000L
            var nextSampleMs = t0
            var totalReadBytes = 0L
            var accumCompute = 0L
            var sliceReads = 0L
            var sliceStartMs = t0
            var maxThermalStatus = -1
            var tempStart = Float.NaN
            var tempEnd = Float.NaN

            RandomAccessFile(tempFile, "r").use { raf ->
                var off = 0L
                while (SystemClock.elapsedRealtime() < endMs && !cancelFlag.get()) {
                    raf.seek(off)
                    val got = raf.read(buf, 0, buf.size)
                    if (got > 0) {
                        totalReadBytes += got
                        sliceReads += got
                        off = (off + got) % fileBytes
                    }
                    // Light deterministic integer/FP compute slice simulating runtime work.
                    var x = 1.0001
                    for (k in 0 until 40000) {
                        x = (x * 0.99997) + 0.000031
                    }
                    accumCompute += x.toBits()

                    val now = SystemClock.elapsedRealtime()
                    if (now >= nextSampleMs) {
                        val elapsedS = (now - t0) / 1000.0
                        val sliceS = ((now - sliceStartMs).coerceAtLeast(1)) / 1000.0
                        val s = sampleThermalAndMem(elapsedS, (sliceReads / (1024.0 * 1024.0)) / sliceS)
                        val st = s.optInt("thermal_status", -1)
                        if (st > maxThermalStatus) maxThermalStatus = st
                        val bt = s.optDouble("battery_temp_c", Double.NaN).toFloat()
                        if (tempStart.isNaN() && !bt.isNaN()) tempStart = bt
                        if (!bt.isNaN()) tempEnd = bt
                        samples.put(s)
                        onProgress(
                            "t=${elapsedS.toInt()}s thermal=${st} temp=${bt}C pss=${s.optInt("total_pss_kb")}KB"
                        )
                        sliceReads = 0L
                        sliceStartMs = now
                        nextSampleMs = now + 10_000L
                    }
                }
                val finalElapsedS = ((SystemClock.elapsedRealtime() - t0).coerceAtLeast(1)) / 1000.0
                val finalSliceS = ((SystemClock.elapsedRealtime() - sliceStartMs).coerceAtLeast(1)) / 1000.0
                val sFinal = sampleThermalAndMem(finalElapsedS, (sliceReads / (1024.0 * 1024.0)) / finalSliceS)
                val st = sFinal.optInt("thermal_status", -1)
                if (st > maxThermalStatus) maxThermalStatus = st
                val bt = sFinal.optDouble("battery_temp_c", Double.NaN).toFloat()
                if (tempStart.isNaN() && !bt.isNaN()) tempStart = bt
                if (!bt.isNaN()) tempEnd = bt
                samples.put(sFinal)
            }

            out.put("duration_requested_s", durationSec)
            out.put("elapsed_s", (SystemClock.elapsedRealtime() - t0) / 1000.0)
            out.put("cancelled", cancelFlag.get())
            out.put("logical_read_bytes", totalReadBytes)
            out.put("compute_checksum", accumCompute)
            out.put("thermal_status_max", maxThermalStatus)
            if (!tempStart.isNaN()) out.put("battery_temp_c_start", tempStart)
            if (!tempEnd.isNaN()) out.put("battery_temp_c_end", tempEnd)
            out.put("samples", samples)
        } finally {
            tempFile.delete()
        }
        return out
    }

    private fun sampleThermalAndMem(elapsedS: Double, sliceMibPerS: Double): JSONObject {
        val pm = getSystemService(POWER_SERVICE) as PowerManager
        val batIntent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        val tempTenths = batIntent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE)
            ?: Int.MIN_VALUE
        val batTempC = if (tempTenths != Int.MIN_VALUE) tempTenths / 10.0 else Double.NaN

        val mem = captureAndroidMemory()
        val obj = JSONObject()
        obj.put("elapsed_s", elapsedS)
        obj.put("slice_read_mib_per_s", sliceMibPerS)
        obj.put("thermal_status", pm.currentThermalStatus)
        if (Build.VERSION.SDK_INT >= 30) {
            obj.put("thermal_headroom_30s", pm.getThermalHeadroom(30).toDouble())
        }
        if (!batTempC.isNaN()) obj.put("battery_temp_c", batTempC)
        obj.put("total_pss_kb", mem.optInt("debug_total_pss_kb", -1))
        obj.put("graphics_kb", mem.optString("summary_graphics_kb", ""))
        obj.put("avail_mem_bytes", mem.optLong("am_avail_mem_bytes", -1L))
        return obj
    }

    fun captureAndroidMemory(): JSONObject {
        val am = getSystemService(ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val dbg = Debug.MemoryInfo()
        Debug.getMemoryInfo(dbg)

        return JSONObject().apply {
            put("am_total_mem_bytes", mi.totalMem)
            put("am_avail_mem_bytes", mi.availMem)
            put("am_threshold_bytes", mi.threshold)
            put("am_low_memory", mi.lowMemory)
            put("debug_total_pss_kb", dbg.totalPss)
            put("debug_total_private_dirty_kb", dbg.totalPrivateDirty)
            put("debug_total_shared_dirty_kb", dbg.totalSharedDirty)
            put("debug_native_pss_kb", dbg.nativePss)
            put("debug_dalvik_pss_kb", dbg.dalvikPss)
            put("debug_other_pss_kb", dbg.otherPss)
            put("summary_java_heap_kb", dbg.getMemoryStat("summary.java-heap") ?: "")
            put("summary_native_heap_kb", dbg.getMemoryStat("summary.native-heap") ?: "")
            put("summary_graphics_kb", dbg.getMemoryStat("summary.graphics") ?: "")
            put("summary_code_kb", dbg.getMemoryStat("summary.code") ?: "")
            put("summary_system_kb", dbg.getMemoryStat("summary.system") ?: "")
        }
    }

    private fun promoteForeground(text: String): Pair<Boolean, String> {
        return try {
            val notif = Notification.Builder(this, CHANNEL_ID)
                .setContentTitle("Inkling G0b Hardware Probe")
                .setContentText(text)
                .setSmallIcon(android.R.drawable.stat_notify_sync)
                .setOngoing(true)
                .build()
            if (Build.VERSION.SDK_INT >= 34) {
                startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
            } else {
                startForeground(NOTIF_ID, notif)
            }
            true to ""
        } catch (t: Throwable) {
            false to t.toString()
        }
    }

    private fun ensureChannel() {
        val nm = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        if (nm.getNotificationChannel(CHANNEL_ID) == null) {
            nm.createNotificationChannel(
                NotificationChannel(
                    CHANNEL_ID,
                    "Inkling Hardware Probe",
                    NotificationManager.IMPORTANCE_LOW
                )
            )
        }
    }

    companion object {
        const val ACTION_STAY_ALIVE = "com.atlas3d.inkling.probe.STAY_ALIVE"
        private const val CHANNEL_ID = "inkling_probe_channel"
        private const val NOTIF_ID = 8101
    }
}
