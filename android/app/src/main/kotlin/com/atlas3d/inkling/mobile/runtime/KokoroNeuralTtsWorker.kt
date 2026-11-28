package com.atlas3d.inkling.mobile.runtime

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.util.Log
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.roundToInt

/**
 * Real on-device neural TTS worker powered by Kokoro-82M INT8 ONNX (Apache 2.0) via ONNX Runtime Android.
 * Expects staged files in `<filesDir>/models/kokoro-82m-onnx/`:
 *   - `model_quantized.onnx` (88 MiB INT8 Kokoro-82M)
 *   - `af_heart.bin`         (510 x 256 float32 voice style embeddings)
 *   - `tokenizer.json`       (IPA phoneme -> token ID map)
 *   - `en_ipa.tsv`           (Misaki US English lexicon word -> Kokoro IPA)
 *
 * Outputs real 24 kHz 16-bit mono PCM WAV spoken speech with zero cloud calls.
 */
class KokoroNeuralTtsWorker(private val modelDir: File) {
    companion object {
        private const val TAG = "KokoroNeuralTts"
        const val WORKER_MODE = "neural_kokoro_82m_int8_onnx_v1"
        private const val SAMPLE_RATE = 24000
        private const val STYLE_DIM = 256
        private const val MAX_PHONEME_TOKENS = 508
    }

    private val lock = Any()
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private var vocab: Map<Char, Int> = emptyMap()
    private var lexicon: Map<String, String> = emptyMap()
    private var styleFloats: FloatArray = FloatArray(0)
    private var styleRows: Int = 0
    private var loadError: String = ""

    fun isModelStaged(): Boolean {
        val onnx = File(modelDir, "model_quantized.onnx")
        val voice = File(modelDir, "af_heart.bin")
        val tok = File(modelDir, "tokenizer.json")
        return onnx.isFile && onnx.length() > 10_000_000L && voice.isFile && tok.isFile
    }

    private fun ensureLoadedLocked(): Boolean {
        if (session != null) return true
        if (!isModelStaged()) return false
        return try {
            val t0 = System.nanoTime()
            // 1. Parse tokenizer.json vocab
            val tokObj = MiniJson.parseObject(File(modelDir, "tokenizer.json").readText(Charsets.UTF_8))
            val modelObj = tokObj["model"] as? Map<*, *> ?: error("Missing model in tokenizer.json")
            val vocabObj = modelObj["vocab"] as? Map<*, *> ?: error("Missing vocab in tokenizer.json")
            val vMap = HashMap<Char, Int>(vocabObj.size * 2)
            for ((k, v) in vocabObj) {
                val ks = k as? String ?: continue
                val id = (v as? Number)?.toInt() ?: continue
                if (ks.length == 1) vMap[ks[0]] = id
            }
            vocab = vMap

            // 2. Load Misaki US English IPA lexicon (optional but gives studio pronunciation)
            val lexFile = File(modelDir, "en_ipa.tsv")
            val lMap = HashMap<String, String>(180_000)
            if (lexFile.isFile) {
                lexFile.bufferedReader(Charsets.UTF_8).useLines { lines ->
                    for (line in lines) {
                        val tab = line.indexOf('\t')
                        if (tab > 0 && tab + 1 < line.length) {
                            lMap[line.substring(0, tab)] = line.substring(tab + 1)
                        }
                    }
                }
            }
            lexicon = lMap

            // 3. Load af_heart.bin style embeddings (little-endian float32 [rows, 256])
            val voiceBytes = File(modelDir, "af_heart.bin").readBytes()
            val nFloats = voiceBytes.size / 4
            val fb = ByteBuffer.wrap(voiceBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
            val sArr = FloatArray(nFloats)
            fb.get(sArr)
            styleFloats = sArr
            styleRows = nFloats / STYLE_DIM

            // 4. Create ONNX Runtime session
            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val ortSession = ortEnv.createSession(File(modelDir, "model_quantized.onnx").absolutePath, opts)
            env = ortEnv
            session = ortSession
            loadError = ""
            val loadMs = (System.nanoTime() - t0) / 1_000_000.0
            Log.i(TAG, "kokoro_loaded vocab=${vocab.size} lex=${lexicon.size} styleRows=$styleRows load_ms=${"%.1f".format(loadMs)}")
            true
        } catch (ex: Throwable) {
            loadError = "${ex.javaClass.simpleName}: ${ex.message}"
            Log.w(TAG, "kokoro_load_failed err=$loadError")
            false
        }
    }

    fun synthesizeWav(text: String, speed: Float = 1.0f): Pair<ByteArray?, String> = synchronized(lock) {
        if (!ensureLoadedLocked()) {
            return null to (loadError.ifBlank { "kokoro_model_not_staged" })
        }
        val ortEnv = env ?: return null to "ort_env_null"
        val ortSession = session ?: return null to "ort_session_null"
        return try {
            val ipa = textToKokoroIpa(text)
            val ids = ipaToTokenIds(ipa)
            if (ids.size < 3) return null to "empty_phonemes"
            val styleRowIdx = (ids.size - 2).coerceIn(0, (styleRows - 1).coerceAtLeast(0))
            val styleVec = FloatArray(STYLE_DIM)
            System.arraycopy(styleFloats, styleRowIdx * STYLE_DIM, styleVec, 0, STYLE_DIM)

            val inputIdsTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(ids), longArrayOf(1L, ids.size.toLong()))
            val styleTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(styleVec), longArrayOf(1L, STYLE_DIM.toLong()))
            val speedTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(floatArrayOf(speed.coerceIn(0.6f, 1.6f))), longArrayOf(1L))
            try {
                val inputs = mapOf(
                    "input_ids" to inputIdsTensor,
                    "style" to styleTensor,
                    "speed" to speedTensor,
                )
                ortSession.run(inputs).use { result ->
                    val outTensor = result[0] as OnnxTensor
                    val fb = outTensor.floatBuffer
                    val nSamples = fb.remaining()
                    val samples = FloatArray(nSamples)
                    fb.get(samples)
                    val wav = encodeFloatPcmToWav(samples, SAMPLE_RATE)
                    wav to ""
                }
            } finally {
                inputIdsTensor.close()
                styleTensor.close()
                speedTensor.close()
            }
        } catch (ex: Throwable) {
            val err = "${ex.javaClass.simpleName}: ${ex.message}"
            Log.w(TAG, "kokoro_synth_failed err=$err")
            null to err
        }
    }

    internal fun textToKokoroIpa(rawText: String): String {
        val cleaned = rawText
            .replace('\n', ' ')
            .replace('\r', ' ')
            .replace(Regex("\\s+"), " ")
            .trim()
            .take(360)
        if (cleaned.isEmpty()) return ""
        val sb = StringBuilder(cleaned.length * 2)
        val tokenRegex = Regex("[A-Za-z']+|[0-9]+|[.,!?;:—…]")
        var first = true
        for (m in tokenRegex.findAll(cleaned)) {
            val tok = m.value
            if (tok.length == 1 && tok[0] in ".,!?;:—…") {
                sb.append(tok)
                continue
            }
            if (!first) sb.append(' ')
            first = false
            val low = tok.lowercase()
            val direct = lexicon[low]
            if (direct != null) {
                sb.append(direct)
            } else if (low.endsWith("s") && low.length > 2 && lexicon.containsKey(low.dropLast(1))) {
                sb.append(lexicon[low.dropLast(1)]).append('z')
            } else if (low.endsWith("ed") && low.length > 3 && lexicon.containsKey(low.dropLast(2))) {
                sb.append(lexicon[low.dropLast(2)]).append('d')
            } else if (low.endsWith("ing") && low.length > 4 && lexicon.containsKey(low.dropLast(3))) {
                sb.append(lexicon[low.dropLast(3)]).append("ɪŋ")
            } else {
                sb.append(fallbackEnglishToIpa(low))
            }
        }
        return sb.toString().trim()
    }

    private fun fallbackEnglishToIpa(word: String): String {
        val sb = StringBuilder(word.length * 2)
        var i = 0
        while (i < word.length) {
            val rem = word.substring(i)
            when {
                rem.startsWith("sh") -> { sb.append('ʃ'); i += 2 }
                rem.startsWith("ch") -> { sb.append('ʧ'); i += 2 }
                rem.startsWith("th") -> { sb.append('θ'); i += 2 }
                rem.startsWith("ng") -> { sb.append('ŋ'); i += 2 }
                rem.startsWith("ph") -> { sb.append('f'); i += 2 }
                rem.startsWith("oo") -> { sb.append('u'); i += 2 }
                rem.startsWith("ee") -> { sb.append('i'); i += 2 }
                rem.startsWith("ai") || rem.startsWith("ay") -> { sb.append('A'); i += 2 }
                rem.startsWith("ou") || rem.startsWith("ow") -> { sb.append('O'); i += 2 }
                else -> {
                    when (val c = word[i]) {
                        'a' -> sb.append('æ')
                        'e' -> sb.append('ɛ')
                        'i' -> sb.append('ɪ')
                        'o' -> sb.append('ɑ')
                        'u' -> sb.append('ʌ')
                        'c' -> sb.append('k')
                        'g' -> sb.append('ɡ')
                        'j' -> sb.append('ʤ')
                        'q' -> sb.append('k')
                        'r' -> sb.append('ɹ')
                        'x' -> sb.append("ks")
                        'y' -> sb.append('j')
                        in 'a'..'z' -> sb.append(c)
                        '0' -> sb.append("zˈɪɹO")
                        '1' -> sb.append("wˈʌn")
                        '2' -> sb.append("tˈu")
                        '3' -> sb.append("θɹˈi")
                        '4' -> sb.append("fˈɔɹ")
                        '5' -> sb.append("fˈIv")
                        '6' -> sb.append("sˈɪks")
                        '7' -> sb.append("sˈɛvən")
                        '8' -> sb.append("ˈAt")
                        '9' -> sb.append("nˈIn")
                    }
                    i += 1
                }
            }
        }
        return sb.toString()
    }

    private fun ipaToTokenIds(ipa: String): LongArray {
        val list = ArrayList<Long>(ipa.length + 2)
        list.add(0L)
        for (ch in ipa) {
            val id = vocab[ch] ?: continue
            list.add(id.toLong())
            if (list.size >= MAX_PHONEME_TOKENS + 1) break
        }
        list.add(0L)
        return list.toLongArray()
    }

    private fun encodeFloatPcmToWav(samples: FloatArray, sampleRate: Int): ByteArray {
        val dataSize = samples.size * 2
        val out = ByteArrayOutputStream(44 + dataSize)
        out.write("RIFF".toByteArray(Charsets.US_ASCII))
        writeLe32(out, 36 + dataSize)
        out.write("WAVE".toByteArray(Charsets.US_ASCII))
        out.write("fmt ".toByteArray(Charsets.US_ASCII))
        writeLe32(out, 16)
        writeLe16(out, 1) // PCM
        writeLe16(out, 1) // mono
        writeLe32(out, sampleRate)
        writeLe32(out, sampleRate * 2)
        writeLe16(out, 2)
        writeLe16(out, 16)
        out.write("data".toByteArray(Charsets.US_ASCII))
        writeLe32(out, dataSize)
        for (f in samples) {
            val clamped = f.coerceIn(-1.0f, 1.0f)
            val s = (clamped * 32767.0f).roundToInt().coerceIn(-32767, 32767)
            writeLe16(out, s and 0xffff)
        }
        return out.toByteArray()
    }

    private fun writeLe16(out: ByteArrayOutputStream, v: Int) {
        out.write(v and 0xff)
        out.write((v ushr 8) and 0xff)
    }

    private fun writeLe32(out: ByteArrayOutputStream, v: Int) {
        out.write(v and 0xff)
        out.write((v ushr 8) and 0xff)
        out.write((v ushr 16) and 0xff)
        out.write((v ushr 24) and 0xff)
    }
}
