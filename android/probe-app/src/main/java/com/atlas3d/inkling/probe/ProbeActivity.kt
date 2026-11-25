package com.atlas3d.inkling.probe

import android.app.Activity
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.Bundle
import android.os.IBinder
import android.util.Log
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream

class ProbeActivity : Activity() {

    private lateinit var statusView: TextView
    private var service: ProbeService? = null
    private var bound = false
    private var pendingIntent: Intent? = null

    private val conn = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, ibinder: IBinder?) {
            service = (ibinder as ProbeService.LocalBinder).getService()
            bound = true
            val p = pendingIntent
            pendingIntent = null
            if (p != null && p.hasExtra("mode")) {
                handleModeIntent(p)
            }
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            bound = false
            service = null
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 48, 32, 32)
        }

        val btnQuick = Button(this).apply {
            text = "Run Quick G0b Probe"
            setOnClickListener { dispatchMode("quick", 3, 4) }
        }
        val btnFull = Button(this).apply {
            text = "Run 15m Thermal G0b Probe"
            setOnClickListener { dispatchMode("full", 900, 16) }
        }
        val btnCancel = Button(this).apply {
            text = "Cancel Active Run"
            setOnClickListener {
                service?.cancelActiveRun()
                appendStatus("Cancel requested.")
            }
        }
        val btnDeathPrep = Button(this).apply {
            text = "Prepare Death Test"
            setOnClickListener { dispatchMode("death_prepare", 1, 4) }
        }
        val btnDeathVerify = Button(this).apply {
            text = "Verify Death Recovery"
            setOnClickListener { dispatchMode("death_verify", 1, 4) }
        }

        statusView = TextView(this).apply {
            text = "Inkling G0b App-UID Probe Ready\n"
            textSize = 13f
        }
        val scroll = ScrollView(this).apply { addView(statusView) }

        root.addView(btnQuick)
        root.addView(btnFull)
        root.addView(btnCancel)
        root.addView(btnDeathPrep)
        root.addView(btnDeathVerify)
        root.addView(scroll)
        setContentView(root)

        if (intent?.hasExtra("mode") == true) {
            pendingIntent = intent
        }
        bindService(Intent(this, ProbeService::class.java), conn, Context.BIND_AUTO_CREATE)
    }

    override fun onNewIntent(newIntent: Intent?) {
        super.onNewIntent(newIntent)
        if (newIntent != null && newIntent.hasExtra("mode")) {
            if (bound && service != null) {
                handleModeIntent(newIntent)
            } else {
                pendingIntent = newIntent
            }
        }
    }

    override fun onDestroy() {
        if (bound) {
            unbindService(conn)
            bound = false
        }
        super.onDestroy()
    }

    private fun handleModeIntent(intent: Intent) {
        val mode = intent.getStringExtra("mode") ?: "quick"
        val defaultSec = if (mode == "full") 900 else 3
        val defaultUfs = if (mode == "full") 16 else 4
        val thermalSec = intent.getIntExtra("thermal_sec", defaultSec)
        val ufsMb = intent.getIntExtra("ufs_mb", defaultUfs)
        dispatchMode(mode, thermalSec, ufsMb)
    }

    private fun dispatchMode(mode: String, thermalSec: Int, ufsMb: Int) {
        val svc = service
        if (svc == null) {
            appendStatus("Service not yet bound; waiting...")
            return
        }
        appendStatus("Starting mode=$mode thermalSec=$thermalSec ufsMb=$ufsMb ...")
        if (mode == "death_prepare") {
            try {
                startForegroundService(
                    Intent(this, ProbeService::class.java).setAction(ProbeService.ACTION_STAY_ALIVE)
                )
            } catch (_: Throwable) {
            }
        }
        svc.runBoundTaskAsync(
            mode = mode,
            thermalSec = thermalSec,
            ufsMb = ufsMb,
            onProgress = { msg -> runOnUiThread { appendStatus(msg) } },
            onComplete = { json ->
                val outFile = File(filesDir, "probe_g0b_report.json")
                writeAtomicJson(outFile, json)
                if (mode == "death_prepare") {
                    File(filesDir, "probe_g0b_death_ready.flag").writeText("1")
                }
                val ok = json.optBoolean("ok", false)
                Log.i(TAG, "INKLING_PROBE_G0B_DONE mode=$mode ok=$ok path=${outFile.absolutePath}")
                runOnUiThread {
                    appendStatus("DONE mode=$mode ok=$ok -> ${outFile.absolutePath}")
                }
            }
        )
    }

    private fun writeAtomicJson(target: File, json: JSONObject) {
        val tmp = File(target.parentFile, "${target.name}.tmp.${android.os.Process.myPid()}")
        FileOutputStream(tmp).use { fos ->
            fos.write(json.toString(2).toByteArray(Charsets.UTF_8))
            fos.fd.sync()
        }
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
    }

    private fun appendStatus(line: String) {
        statusView.append(line + "\n")
    }

    companion object {
        private const val TAG = "InklingProbe"
    }
}
