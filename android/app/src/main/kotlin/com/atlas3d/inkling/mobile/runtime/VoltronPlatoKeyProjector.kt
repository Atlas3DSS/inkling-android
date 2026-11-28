package com.atlas3d.inkling.mobile.runtime

import java.io.Closeable
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest

/**
 * Frozen Wave A Z-Image / Z-Image-Turbo Plato's Key contract pins (`#914 <-> #943`, `att-efbf4370`).
 *
 * Matches `/mnt/storage/omni_platos_keys_images/loaders/target_registry.py` and
 * `/mnt/storage/omni_platos_keys_images/wave_a/z_image_turbo/z_image_turbo_fit_valdev_report.json`.
 */
object VoltronZImageTurboKeySpec {
    const val TARGET_ID: String = "z_image_turbo"
    const val TARGET_ENCODER_ID: String = "Tongyi-MAI/Z-Image-Turbo"
    const val CANONICAL_BASE_REPO: String = "Tongyi-MAI/Z-Image"
    const val CANONICAL_BASE_SHA: String = "04cc4abb7c5069926f75c9bfde9ef43d49423021"
    const val CANONICAL_TURBO_REPO: String = "Tongyi-MAI/Z-Image-Turbo"
    const val CANONICAL_TURBO_SHA: String = "f332072aa78be7aecdf3ee76d5c247082da564a6"
    const val SOURCE_LAYER: Int = -2 // Qwen3-4B hidden_states[35], unnormalized, pre-cap_embedder
    const val DONOR_MODEL_ID: String = "thinkingmachines/Inkling-2-Mini"
    const val DONOR_TAP_SPEC: String = "concat_all4"
    val DONOR_TAP_SLOTS: List<String> = listOf("visit_5", "visit_23", "visit_41", "final_xf_normed")
    const val DONOR_HIDDEN_SIZE: Int = 2304
    const val DONOR_NUM_TAPS: Int = 4
    const val D_DONOR: Int = DONOR_HIDDEN_SIZE * DONOR_NUM_TAPS // 9216
    const val D_TARGET: Int = 2560
    const val FORBIDDEN_COORD: Int = 2027
    const val PREFIX_TOKENS: Int = 3
    const val SUFFIX_TOKENS: Int = 5
    const val FROZEN_PRIMARY_KEY_BYTES: Long = 47_252_298L
    const val FROZEN_PRIMARY_KEY_SHA256: String =
        "ea18a75d8f03992c3e39fbc3480d69470039fe29c4fa0e525f8500332789bc82"
    const val FROZEN_B0_SHUFFLED_KEY_SHA256: String =
        "4e2ef122ea7a1e6923cf6624350b64a085ba8a17da2dfc7a1341964af56fcb7d"
}

/**
 * Exact IEEE 754 binary16 (`<f2`) <-> Float32 codec with round-to-nearest-even (matching NumPy `<f2`).
 */
object HalfFloatCodec {
    private val FP16_TO_FLOAT: FloatArray = FloatArray(65536) { bits -> decodeBitsSlow(bits) }

    private fun decodeBitsSlow(bits: Int): Float {
        val sign = (bits and 0x8000) shl 16
        val exp = (bits ushr 10) and 0x1f
        val mant = bits and 0x03ff
        val fBits = when (exp) {
            0 -> {
                if (mant == 0) {
                    sign
                } else {
                    var e = -14
                    var m = mant
                    while ((m and 0x0400) == 0) {
                        m = m shl 1
                        e -= 1
                    }
                    m = m and 0x03ff
                    sign or ((e + 127) shl 23) or (m shl 13)
                }
            }
            0x1f -> {
                if (mant == 0) {
                    sign or 0x7f800000
                } else {
                    sign or 0x7fc00000 or (mant shl 13)
                }
            }
            else -> sign or ((exp + 112) shl 23) or (mant shl 13)
        }
        return java.lang.Float.intBitsToFloat(fBits)
    }

    fun fp16BitsToFloat(bits: Int): Float = FP16_TO_FLOAT[bits and 0xffff]

    /**
     * Converts IEEE 754 Float32 to binary16 using exact round-to-nearest-even semantics.
     */
    fun floatToFp16Bits(value: Float): Int {
        val fBits = java.lang.Float.floatToRawIntBits(value)
        val sign = (fBits ushr 16) and 0x8000
        val exp = (fBits ushr 23) and 0xff
        val mant = fBits and 0x007fffff

        if (exp == 0xff) {
            // NaN or Inf
            return if (mant == 0) {
                sign or 0x7c00
            } else {
                sign or 0x7e00 or (mant ushr 13)
            }
        }

        val unbiased = exp - 127
        if (unbiased > 15) {
            // Overflow -> +/-Inf
            return sign or 0x7c00
        }

        if (unbiased >= -14) {
            // Normal FP16
            val hExp = unbiased + 15
            val hMant = mant ushr 13
            val rem = mant and 0x1fff
            val roundUp = rem > 0x1000 || (rem == 0x1000 && (hMant and 1) != 0)
            var out = sign or (hExp shl 10) or hMant
            if (roundUp) out += 1
            return out
        }

        if (unbiased >= -25) {
            // Subnormal FP16 (or rounds up to smallest normal 0x0400)
            val fullMant = mant or 0x00800000
            val shift = -14 - unbiased + 13 // in 14..25
            val hMant = fullMant ushr shift
            val mask = (1 shl shift) - 1
            val half = 1 shl (shift - 1)
            val rem = fullMant and mask
            val roundUp = rem > half || (rem == half && (hMant and 1) != 0)
            var out = sign or hMant
            if (roundUp) out += 1
            return out
        }

        // Underflow -> signed zero
        return sign
    }

    fun encodeDoubleArrayToFp16Le(values: DoubleArray): ByteArray {
        val out = ByteArray(values.size * 2)
        var i = 0
        while (i < values.size) {
            val h = floatToFp16Bits(values[i].toFloat())
            out[i * 2] = (h and 0xff).toByte()
            out[i * 2 + 1] = ((h ushr 8) and 0xff).toByte()
            i++
        }
        return out
    }

    fun decodeFp16LeToFloatArray(bytes: ByteArray): FloatArray {
        require((bytes.size and 1) == 0) { "FP16 byte array length must be even, got ${bytes.size}" }
        val n = bytes.size ushr 1
        val out = FloatArray(n)
        var i = 0
        while (i < n) {
            val lo = bytes[i * 2].toInt() and 0xff
            val hi = bytes[i * 2 + 1].toInt() and 0xff
            out[i] = FP16_TO_FLOAT[(hi shl 8) or lo]
            i++
        }
        return out
    }
}

private data class SafetensorsEntry(
    val name: String,
    val dtype: String,
    val shape: IntArray,
    val startOffset: Long,
    val endOffset: Long,
) {
    val byteLength: Long get() = endOffset - startOffset
    val numElements: Long
        get() {
            var acc = 1L
            for (d in shape) acc *= d.toLong()
            return acc
        }
}

/**
 * Optional native ARMv8.2-A NEON FP16 JNI accelerator (`libplatos_key_jni.so`).
 * Loads lazily on Android devices; returns false cleanly in JVM unit tests so pure-Kotlin fallback runs.
 */
object VoltronPlatoKeyNative {
    @Volatile private var loaded: Boolean = false
    @Volatile private var attempted: Boolean = false

    fun isAvailable(): Boolean {
        if (loaded) return true
        if (attempted) return false
        synchronized(this) {
            if (loaded) return true
            attempted = true
            return try {
                System.loadLibrary("platos_key_jni")
                loaded = true
                true
            } catch (_: Throwable) {
                false
            }
        }
    }

    external fun nativeOpen(path: String, expectedSha256: String): Long
    external fun nativeProjectTapsToFp16(
        handle: Long,
        tapsL4H: FloatArray,
        seqLen: Int,
        includeBookends: Boolean,
        numThreads: Int,
    ): ByteArray?
    external fun nativeGetLastError(): String
    external fun nativeClose(handle: Long)
}

/**
 * Zero-dependency on-device `platos_key_v2` `.safetensors` loader + affine projector for Voltron `#914`.
 *
 * Memory-maps the `R` matrix (`[9216, 2560]` FP16 = 47.19 MiB) directly via `FileChannel.map` (zero Java heap
 * allocation for `R`) and evaluates the exact FP64 affine map matching
 * `/mnt/storage/omni_platos_keys_images/loaders/platos_key_schema.py`:
 *
 *     y_hat = target_mean + scale * ((x - donor_mean) @ R)
 *
 * Enforces fail-closed SHA-256 key verification, fail-closed `d_2027 == 0.0` verification on donor taps,
 * and packs directly into `VPKE v1` (`<= 2 MiB`) packets for `POST /v1/voltron/media`.
 */
class VoltronPlatoKeyProjector private constructor(
    val keyFile: File,
    val keySha256: String,
    val metadata: Map<String, String>,
    val dDonor: Int,
    val dTarget: Int,
    val rDtype: String,
    val scale: Double,
    private val donorMean: DoubleArray,
    private val targetMean: DoubleArray,
    val prefixEmbeds: DoubleArray?,
    val prefixTokens: Int,
    val suffixEmbeds: DoubleArray?,
    val suffixTokens: Int,
    private val raf: RandomAccessFile,
    private val rMapped: MappedByteBuffer,
    private var nativeHandle: Long = 0L,
) : Closeable {

    val targetId: String
        get() = metadata["target_id"].orEmpty().ifBlank { VoltronZImageTurboKeySpec.TARGET_ID }

    val targetEncoderId: String
        get() = metadata["target_encoder_id"].orEmpty().ifBlank { VoltronZImageTurboKeySpec.TARGET_ENCODER_ID }

    val tapSpec: String
        get() = metadata["tap_spec"].orEmpty().ifBlank { VoltronZImageTurboKeySpec.DONOR_TAP_SPEC }

    val format: String
        get() = metadata["format"].orEmpty().ifBlank { "platos_key_v2" }

    val hasPrefixEmbeds: Boolean get() = prefixEmbeds != null && prefixTokens > 0
    val hasSuffixEmbeds: Boolean get() = suffixEmbeds != null && suffixTokens > 0

    /**
     * Projects native Inkling-2-Mini taps `[seqLen, 4, 2304]` (flattened row-major) into target conditioning
     * `[outSeqLen, dTarget]` in FP64 (fail-closed on `d_2027 != 0.0` or non-finite values).
     */
    fun projectTapsToDouble(
        tapsL4H: FloatArray,
        seqLen: Int,
        includeBookends: Boolean = false,
        forbiddenCoord: Int = VoltronZImageTurboKeySpec.FORBIDDEN_COORD,
    ): DoubleArray {
        verifyDonorD2027Zero(tapsL4H, seqLen, forbiddenCoord)
        val features = extractTapMatrix(tapsL4H, seqLen, tapSpec)
        return projectFeaturesToDouble(features, seqLen, includeBookends)
    }

    /**
     * Projects pre-extracted donor features `[seqLen, dDonor]` (row-major) into `[outSeqLen, dTarget]` FP64.
     */
    fun projectFeaturesToDouble(
        featuresLD: DoubleArray,
        seqLen: Int,
        includeBookends: Boolean = false,
    ): DoubleArray {
        require(seqLen >= 1) { "seqLen must be >= 1, got $seqLen" }
        require(featuresLD.size == seqLen * dDonor) {
            "Expected ${seqLen * dDonor} donor feature elements, got ${featuresLD.size}"
        }

        // Center x - donor_mean
        val centered = DoubleArray(seqLen * dDonor)
        for (t in 0 until seqLen) {
            val base = t * dDonor
            for (i in 0 until dDonor) {
                val v = featuresLD[base + i]
                require(v.isFinite()) { "Non-finite donor feature at token=$t col=$i" }
                centered[base + i] = v - donorMean[i]
            }
        }

        // Sequential row-major sweep over mmap'd R[dDonor, dTarget] (reads 47 MiB once for all tokens)
        val acc = DoubleArray(seqLen * dTarget)
        val rBuf = rMapped.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        if (rDtype == "F16") {
            val rowBytes = ByteArray(dTarget * 2)
            val rowFloats = DoubleArray(dTarget)
            for (i in 0 until dDonor) {
                rBuf.position(i * dTarget * 2)
                rBuf.get(rowBytes)
                var j = 0
                while (j < dTarget) {
                    val lo = rowBytes[j * 2].toInt() and 0xff
                    val hi = rowBytes[j * 2 + 1].toInt() and 0xff
                    rowFloats[j] = HalfFloatCodec.fp16BitsToFloat((hi shl 8) or lo).toDouble()
                    j++
                }
                for (t in 0 until seqLen) {
                    val c = centered[t * dDonor + i]
                    if (c == 0.0) continue
                    val outOff = t * dTarget
                    var k = 0
                    while (k < dTarget) {
                        acc[outOff + k] += c * rowFloats[k]
                        k++
                    }
                }
            }
        } else if (rDtype == "F32") {
            val rowBytes = ByteArray(dTarget * 4)
            val rowBb = ByteBuffer.wrap(rowBytes).order(ByteOrder.LITTLE_ENDIAN)
            val rowFloats = DoubleArray(dTarget)
            for (i in 0 until dDonor) {
                rBuf.position(i * dTarget * 4)
                rBuf.get(rowBytes)
                rowBb.clear()
                var j = 0
                while (j < dTarget) {
                    rowFloats[j] = rowBb.float.toDouble()
                    j++
                }
                for (t in 0 until seqLen) {
                    val c = centered[t * dDonor + i]
                    if (c == 0.0) continue
                    val outOff = t * dTarget
                    var k = 0
                    while (k < dTarget) {
                        acc[outOff + k] += c * rowFloats[k]
                        k++
                    }
                }
            }
        } else {
            error("Unsupported R dtype: $rDtype")
        }

        // Apply target_mean + scale * proj and verify finiteness
        for (t in 0 until seqLen) {
            val outOff = t * dTarget
            for (j in 0 until dTarget) {
                val y = targetMean[j] + scale * acc[outOff + j]
                require(y.isFinite()) { "Non-finite projected embedding at token=$t col=$j" }
                acc[outOff + j] = y
            }
        }

        if (!includeBookends || (!hasPrefixEmbeds && !hasSuffixEmbeds)) {
            return acc
        }

        val preN = if (hasPrefixEmbeds) prefixTokens else 0
        val sufN = if (hasSuffixEmbeds) suffixTokens else 0
        val out = DoubleArray((preN + seqLen + sufN) * dTarget)
        var dst = 0
        if (preN > 0 && prefixEmbeds != null) {
            System.arraycopy(prefixEmbeds, 0, out, dst, prefixEmbeds.size)
            dst += prefixEmbeds.size
        }
        System.arraycopy(acc, 0, out, dst, acc.size)
        dst += acc.size
        if (sufN > 0 && suffixEmbeds != null) {
            System.arraycopy(suffixEmbeds, 0, out, dst, suffixEmbeds.size)
        }
        return out
    }

    /**
     * Projects native Inkling-2-Mini taps `[seqLen, 4, 2304]` and packs directly into a verified
     * `VPKE v1` FP16 LAN conditioning packet (`<= 2 MiB`) matching `PlatosKeyConditioning.build_voltron_mobile_packet`.
     */
    fun projectTapsToVpkePacket(
        tapsL4H: FloatArray,
        seqLen: Int,
        includeBookends: Boolean = false,
        sourceLayer: Int = VoltronZImageTurboKeySpec.SOURCE_LAYER,
        maxPacketBytes: Int = VoltronPlatoKeyPacket.MAX_PACKET_BYTES,
    ): ByteArray {
        val nativeFp16 = if (nativeHandle != 0L) {
            verifyDonorD2027Zero(tapsL4H, seqLen)
            VoltronPlatoKeyNative.nativeProjectTapsToFp16(nativeHandle, tapsL4H, seqLen, includeBookends, 0)
        } else {
            null
        }
        val fp16Bytes: ByteArray
        val outSeqLen: Int
        if (nativeFp16 != null) {
            fp16Bytes = nativeFp16
            outSeqLen = fp16Bytes.size / (dTarget * 2)
        } else {
            val projected = projectTapsToDouble(tapsL4H, seqLen, includeBookends = includeBookends)
            outSeqLen = projected.size / dTarget
            fp16Bytes = HalfFloatCodec.encodeDoubleArrayToFp16Le(projected)
        }
        return VoltronPlatoKeyPacket.pack(
            fp16PayloadBytes = fp16Bytes,
            seqLen = outSeqLen,
            dim = dTarget,
            validLen = outSeqLen,
            targetId = targetId,
            targetEncoderId = targetEncoderId,
            sourceLayer = sourceLayer,
            donorTapSpec = tapSpec,
            keyVersionSha256 = keySha256,
            maxPacketBytes = maxPacketBytes,
        )
    }

    override fun close() {
        val h = nativeHandle
        nativeHandle = 0L
        if (h != 0L) {
            runCatching { VoltronPlatoKeyNative.nativeClose(h) }
        }
        raf.close()
    }

    companion object {
        private const val MAX_HEADER_BYTES: Long = 16L * 1024L * 1024L

        fun sha256File(file: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            val buf = ByteArray(256 * 1024)
            file.inputStream().use { input ->
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it) }
        }

        fun verifyDonorD2027Zero(
            tapsL4H: FloatArray,
            seqLen: Int,
            forbiddenCoord: Int = VoltronZImageTurboKeySpec.FORBIDDEN_COORD,
        ) {
            val hidden = VoltronZImageTurboKeySpec.DONOR_HIDDEN_SIZE
            val slots = VoltronZImageTurboKeySpec.DONOR_NUM_TAPS
            require(seqLen >= 1) { "Donor taps seqLen must be >= 1, got $seqLen" }
            require(tapsL4H.size == seqLen * slots * hidden) {
                "Expected [seqLen=$seqLen, 4, 2304] (${seqLen * slots * hidden} floats), got ${tapsL4H.size}"
            }
            require(forbiddenCoord in 0 until hidden) { "Invalid forbiddenCoord=$forbiddenCoord" }
            for (t in 0 until seqLen) {
                for (s in 0 until slots) {
                    val v = tapsL4H[(t * slots + s) * hidden + forbiddenCoord]
                    require(v.isFinite() && v == 0.0f) {
                        "Forbidden Inkling coordinate d_$forbiddenCoord non-zero/non-finite at token=$t slot=$s: $v"
                    }
                }
            }
        }

        fun extractTapMatrix(
            tapsL4H: FloatArray,
            seqLen: Int,
            tapSpec: String,
        ): DoubleArray {
            val hidden = VoltronZImageTurboKeySpec.DONOR_HIDDEN_SIZE
            val slots = VoltronZImageTurboKeySpec.DONOR_NUM_TAPS
            if (tapSpec == "concat_all4") {
                val out = DoubleArray(tapsL4H.size)
                var i = 0
                while (i < tapsL4H.size) {
                    out[i] = tapsL4H[i].toDouble()
                    i++
                }
                return out
            }
            val slotIdx = VoltronZImageTurboKeySpec.DONOR_TAP_SLOTS.indexOf(tapSpec)
            require(slotIdx >= 0) {
                "Unsupported tap_spec '$tapSpec'; expected concat_all4 or ${VoltronZImageTurboKeySpec.DONOR_TAP_SLOTS}"
            }
            val out = DoubleArray(seqLen * hidden)
            for (t in 0 until seqLen) {
                val srcBase = (t * slots + slotIdx) * hidden
                val dstBase = t * hidden
                for (c in 0 until hidden) {
                    out[dstBase + c] = tapsL4H[srcBase + c].toDouble()
                }
            }
            return out
        }

        fun open(
            file: File,
            expectedSha256: String? = null,
        ): VoltronPlatoKeyProjector {
            require(file.isFile && file.length() > 16L) {
                "Plato's Key safetensors file missing or empty: ${file.absolutePath}"
            }
            val actualSha = sha256File(file)
            if (!expectedSha256.isNullOrBlank()) {
                require(actualSha.equals(expectedSha256.trim(), ignoreCase = true)) {
                    "Plato's Key SHA-256 mismatch: $actualSha != $expectedSha256"
                }
            }

            val raf = RandomAccessFile(file, "r")
            try {
                val lenBytes = ByteArray(8)
                raf.readFully(lenBytes)
                val headerLen = ByteBuffer.wrap(lenBytes).order(ByteOrder.LITTLE_ENDIAN).long
                require(headerLen in 2L..MAX_HEADER_BYTES && 8L + headerLen <= file.length()) {
                    "Invalid safetensors header length: $headerLen"
                }
                val headerBytes = ByteArray(headerLen.toInt())
                raf.readFully(headerBytes)
                val dataStart = 8L + headerLen
                val dataLen = file.length() - dataStart

                val rootObj = MiniJson.parseObject(String(headerBytes, Charsets.UTF_8))
                val metaMap = linkedMapOf<String, String>()
                val rawMeta = rootObj["__metadata__"] as? Map<*, *>
                rawMeta?.forEach { (k, v) ->
                    if (k is String && v != null) metaMap[k] = v.toString()
                }

                val entries = linkedMapOf<String, SafetensorsEntry>()
                rootObj.forEach { (name, value) ->
                    if (name == "__metadata__") return@forEach
                    val spec = value as? Map<*, *> ?: return@forEach
                    val dtype = (spec["dtype"] as? String).orEmpty()
                    val shapeRaw = (spec["shape"] as? List<*>).orEmpty()
                    val shape = IntArray(shapeRaw.size) { idx -> (shapeRaw[idx] as Number).toInt() }
                    val offsetsRaw = (spec["data_offsets"] as? List<*>).orEmpty()
                    require(offsetsRaw.size == 2) { "Missing data_offsets for tensor '$name'" }
                    val sOff = (offsetsRaw[0] as Number).toLong()
                    val eOff = (offsetsRaw[1] as Number).toLong()
                    require(sOff in 0L..eOff && eOff <= dataLen) {
                        "Tensor '$name' offsets [$sOff, $eOff] out of data bounds [0, $dataLen]"
                    }
                    val elemSize = dtypeElemBytes(dtype)
                    val entry = SafetensorsEntry(name, dtype, shape, sOff, eOff)
                    require(entry.byteLength == entry.numElements * elemSize) {
                        "Tensor '$name' byte size ${entry.byteLength} != numel(${entry.numElements}) * $elemSize"
                    }
                    entries[name] = entry
                }

                val rEntry = entries["R"] ?: throw IllegalArgumentException("Missing tensor 'R'")
                val dmEntry = entries["donor_mean"] ?: throw IllegalArgumentException("Missing tensor 'donor_mean'")
                val tmEntry = entries["target_mean"] ?: throw IllegalArgumentException("Missing tensor 'target_mean'")
                val scEntry = entries["scale"] ?: throw IllegalArgumentException("Missing tensor 'scale'")

                require(rEntry.shape.size == 2) { "Expected 2D R, got ${rEntry.shape.contentToString()}" }
                val dDonor = rEntry.shape[0]
                val dTarget = rEntry.shape[1]
                require(dmEntry.shape.size == 1 && dmEntry.shape[0] == dDonor) {
                    "donor_mean shape ${dmEntry.shape.contentToString()} != [$dDonor]"
                }
                require(tmEntry.shape.size == 1 && tmEntry.shape[0] == dTarget) {
                    "target_mean shape ${tmEntry.shape.contentToString()} != [$dTarget]"
                }
                require(scEntry.numElements == 1L) {
                    "scale shape ${scEntry.shape.contentToString()} must have 1 element"
                }
                require(rEntry.dtype == "F16" || rEntry.dtype == "F32") {
                    "Unsupported R dtype '${rEntry.dtype}' (expected F16 or F32)"
                }

                val donorMean = readTensorAsDoubles(raf, dataStart, dmEntry)
                val targetMean = readTensorAsDoubles(raf, dataStart, tmEntry)
                val scale = readTensorAsDoubles(raf, dataStart, scEntry)[0]

                val preEntry = entries["prefix_embeds"]
                var preArr: DoubleArray? = null
                var preTokens = 0
                if (preEntry != null) {
                    require(preEntry.shape.size == 2 && preEntry.shape[1] == dTarget) {
                        "prefix_embeds shape ${preEntry.shape.contentToString()} incompatible with dTarget=$dTarget"
                    }
                    preTokens = preEntry.shape[0]
                    preArr = readTensorAsDoubles(raf, dataStart, preEntry)
                }

                val sufEntry = entries["suffix_embeds"]
                var sufArr: DoubleArray? = null
                var sufTokens = 0
                if (sufEntry != null) {
                    require(sufEntry.shape.size == 2 && sufEntry.shape[1] == dTarget) {
                        "suffix_embeds shape ${sufEntry.shape.contentToString()} incompatible with dTarget=$dTarget"
                    }
                    sufTokens = sufEntry.shape[0]
                    sufArr = readTensorAsDoubles(raf, dataStart, sufEntry)
                }

                val rMapped = raf.channel.map(
                    FileChannel.MapMode.READ_ONLY,
                    dataStart + rEntry.startOffset,
                    rEntry.byteLength,
                )

                val nativeHandle = if (rEntry.dtype == "F16" && VoltronPlatoKeyNative.isAvailable()) {
                    runCatching {
                        VoltronPlatoKeyNative.nativeOpen(file.absolutePath, actualSha)
                    }.getOrDefault(0L)
                } else {
                    0L
                }

                return VoltronPlatoKeyProjector(
                    keyFile = file,
                    keySha256 = actualSha,
                    metadata = metaMap,
                    dDonor = dDonor,
                    dTarget = dTarget,
                    rDtype = rEntry.dtype,
                    scale = scale,
                    donorMean = donorMean,
                    targetMean = targetMean,
                    prefixEmbeds = preArr,
                    prefixTokens = preTokens,
                    suffixEmbeds = sufArr,
                    suffixTokens = sufTokens,
                    raf = raf,
                    rMapped = rMapped,
                    nativeHandle = nativeHandle,
                )
            } catch (t: Throwable) {
                runCatching { raf.close() }
                throw t
            }
        }

        private fun dtypeElemBytes(dtype: String): Long = when (dtype) {
            "F16", "BF16" -> 2L
            "F32" -> 4L
            "F64" -> 8L
            else -> throw IllegalArgumentException("Unsupported safetensors dtype: $dtype")
        }

        private fun readTensorAsDoubles(
            raf: RandomAccessFile,
            dataStart: Long,
            entry: SafetensorsEntry,
        ): DoubleArray {
            val nBytes = entry.byteLength.toInt()
            val raw = ByteArray(nBytes)
            raf.seek(dataStart + entry.startOffset)
            raf.readFully(raw)
            val n = entry.numElements.toInt()
            val out = DoubleArray(n)
            when (entry.dtype) {
                "F16" -> {
                    var i = 0
                    while (i < n) {
                        val lo = raw[i * 2].toInt() and 0xff
                        val hi = raw[i * 2 + 1].toInt() and 0xff
                        out[i] = HalfFloatCodec.fp16BitsToFloat((hi shl 8) or lo).toDouble()
                        i++
                    }
                }
                "F32" -> {
                    val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
                    var i = 0
                    while (i < n) {
                        out[i] = bb.float.toDouble()
                        i++
                    }
                }
                "F64" -> {
                    val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
                    var i = 0
                    while (i < n) {
                        out[i] = bb.double
                        i++
                    }
                }
                else -> throw IllegalArgumentException("Unsupported tensor dtype ${entry.dtype} for ${entry.name}")
            }
            return out
        }
    }
}
