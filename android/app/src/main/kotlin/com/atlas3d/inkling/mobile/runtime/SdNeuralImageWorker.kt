package com.atlas3d.inkling.mobile.runtime

import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.zip.CRC32
import java.util.zip.Deflater

/**
 * Real on-device neural image diffusion worker powered by stable-diffusion.cpp (MIT)
 * running 1-step distilled SDXS-512 Q8_0 GGUF (651 MiB) in symbol-isolated `libsd_worker_jni.so`.
 * Expects `<filesDir>/models/sdxs-512-gguf/sdxs-512-tinySDdistilled_Q8_0.gguf`.
 */
class SdNeuralImageWorker(private val modelDir: File) {
    companion object {
        private const val TAG = "SdNeuralImage"
        const val WORKER_MODE = "neural_sdxs512_q8_gguf_1step_v1"
        private const val MODEL_FILENAME = "sdxs-512-tinySDdistilled_Q8_0.gguf"

        @Volatile private var nativeLoaded: Boolean = false
        @Volatile private var nativeLoadAttempted: Boolean = false

        private fun ensureNativeLib(): Boolean {
            if (nativeLoaded) return true
            if (nativeLoadAttempted) return false
            synchronized(this) {
                if (nativeLoaded) return true
                nativeLoadAttempted = true
                return try {
                    System.loadLibrary("sd_worker_jni")
                    nativeLoaded = true
                    true
                } catch (ex: Throwable) {
                    Log.w(TAG, "sd_worker_jni_unavailable err=${ex.message}")
                    false
                }
            }
        }
    }

    private external fun nativeInit(modelPath: String, nThreads: Int): Long
    private external fun nativeGenerateRgb(
        handle: Long,
        prompt: String,
        width: Int,
        height: Int,
        steps: Int,
        cfgScale: Float,
        seed: Long,
    ): ByteArray?
    private external fun nativeGetLastError(): String
    private external fun nativeDestroy(handle: Long)

    private val lock = Any()
    private var handle: Long = 0L
    private var lastErr: String = ""

    fun isModelStaged(): Boolean {
        val f = File(modelDir, MODEL_FILENAME)
        return f.isFile && f.length() > 100_000_000L
    }

    fun generatePng(
        prompt: String,
        width: Int = 512,
        height: Int = 512,
        seed: Long = 42L,
    ): Pair<ByteArray?, String> = synchronized(lock) {
        if (!isModelStaged()) return null to "sdxs512_model_not_staged"
        if (!ensureNativeLib()) return null to "sd_worker_jni_not_loaded"
        val w = ((width.coerceIn(256, 512) + 63) / 64) * 64
        val h = ((height.coerceIn(256, 512) + 63) / 64) * 64
        if (handle == 0L) {
            val t0 = System.nanoTime()
            val threads = Runtime.getRuntime().availableProcessors().coerceIn(4, 6)
            handle = nativeInit(File(modelDir, MODEL_FILENAME).absolutePath, threads)
            if (handle == 0L) {
                lastErr = runCatching { nativeGetLastError() }.getOrDefault("nativeInit_failed")
                return null to lastErr
            }
            val loadMs = (System.nanoTime() - t0) / 1_000_000.0
            Log.i(TAG, "sdxs512_loaded threads=$threads load_ms=${"%.1f".format(loadMs)}")
        }
        val tGen = System.nanoTime()
        val rgb = nativeGenerateRgb(handle, prompt, w, h, 1, 1.0f, seed)
        if (rgb == null || rgb.size < w * h * 3) {
            lastErr = runCatching { nativeGetLastError() }.getOrDefault("nativeGenerateRgb_failed")
            return null to lastErr
        }
        val genMs = (System.nanoTime() - tGen) / 1_000_000.0
        val png = encodeRgbToPng(rgb, w, h)
        Log.i(TAG, "sdxs512_generated ${w}x${h} steps=1 rgb=${rgb.size} png=${png.size} gen_ms=${"%.1f".format(genMs)}")
        png to ""
    }

    private fun encodeRgbToPng(rgb: ByteArray, width: Int, height: Int): ByteArray {
        val rowBytes = width * 3
        val raw = ByteArray(height * (1 + rowBytes))
        for (y in 0 until height) {
            val dstRow = y * (1 + rowBytes)
            raw[dstRow] = 0
            System.arraycopy(rgb, y * rowBytes, raw, dstRow + 1, rowBytes)
        }
        val deflater = Deflater(Deflater.BEST_SPEED)
        deflater.setInput(raw)
        deflater.finish()
        val idat = ByteArrayOutputStream(raw.size / 2)
        val buf = ByteArray(16384)
        while (!deflater.finished()) {
            val n = deflater.deflate(buf)
            if (n > 0) idat.write(buf, 0, n)
        }
        deflater.end()

        val ihdr = ByteArrayOutputStream(13).apply {
            writeBe32(this, width)
            writeBe32(this, height)
            write(8); write(2); write(0); write(0); write(0)
        }.toByteArray()

        val out = ByteArrayOutputStream(idat.size() + 64)
        out.write(byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A))
        writeChunk(out, "IHDR", ihdr)
        writeChunk(out, "IDAT", idat.toByteArray())
        writeChunk(out, "IEND", ByteArray(0))
        return out.toByteArray()
    }

    private fun writeBe32(out: ByteArrayOutputStream, v: Int) {
        out.write((v ushr 24) and 0xff)
        out.write((v ushr 16) and 0xff)
        out.write((v ushr 8) and 0xff)
        out.write(v and 0xff)
    }

    private fun writeChunk(out: ByteArrayOutputStream, tag: String, data: ByteArray) {
        val tagBytes = tag.toByteArray(Charsets.US_ASCII)
        writeBe32(out, data.size)
        out.write(tagBytes)
        out.write(data)
        val crc = CRC32()
        crc.update(tagBytes)
        crc.update(data)
        writeBe32(out, crc.value.toInt())
    }
}
