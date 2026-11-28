package com.atlas3d.inkling.mobile.runtime

import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest

/**
 * Exact Kotlin wire codec & fail-closed verifier for `VPKE` v1 Plato's Key LAN conditioning packets,
 * matching `/mnt/storage/omni_platos_keys_images/loaders/platos_key_schema.py` (#914 <-> #943).
 *
 * Wire layout (little-endian):
 *   [0:4]     magic "VPKE"
 *   [4:6]     uint16 version = 1
 *   [6:10]    uint32 header_json_len
 *   [10:10+H] UTF-8 canonical JSON header (sorted keys, compact separators)
 *   [10+H:]   contiguous row-major IEEE 754 binary16 (`<f2`) `[seq_len, dim]` payload
 */
data class VpkeHeader(
    val schemaVersion: String,
    val targetId: String,
    val targetEncoderId: String,
    val sourceLayer: Int,
    val preCapEmbedder: Boolean,
    val dtype: String,
    val layout: String,
    val seqLen: Int,
    val validLen: Int,
    val dim: Int,
    val donorTapSpec: String,
    val donorForbiddenCoordD2027ZeroMasked: Boolean,
    val keyVersionSha256: String,
    val payloadNbytes: Int,
    val payloadSha256: String,
)

data class VpkeDecodedPacket(
    val header: VpkeHeader,
    val fp16PayloadBytes: ByteArray,
    val packetSha256: String,
)

object VoltronPlatoKeyPacket {
    val MAGIC: ByteArray = byteArrayOf('V'.code.toByte(), 'P'.code.toByte(), 'K'.code.toByte(), 'E'.code.toByte())
    const val VERSION: Int = 1
    const val SCHEMA_VERSION: String = "voltron-plato-cond-packet/v1"
    const val MAX_PACKET_BYTES: Int = 2 * 1024 * 1024 // 2,097,152 bytes

    fun hasVpkeMagic(bytes: ByteArray): Boolean =
        bytes.size >= 4 &&
            bytes[0] == MAGIC[0] &&
            bytes[1] == MAGIC[1] &&
            bytes[2] == MAGIC[2] &&
            bytes[3] == MAGIC[3]

    fun sha256Hex(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    /**
     * Checks that every IEEE 754 binary16 element in a little-endian `<f2` byte array is finite
     * (exponent bits `[14:10] != 0x1F`, i.e., neither NaN nor +/-Inf).
     */
    fun allFp16Finite(payload: ByteArray): Boolean {
        if ((payload.size and 1) != 0) return false
        var i = 0
        while (i < payload.size) {
            val hi = payload[i + 1].toInt() and 0xff
            if ((hi and 0x7c) == 0x7c) return false
            i += 2
        }
        return true
    }

    fun pack(
        fp16PayloadBytes: ByteArray,
        seqLen: Int,
        dim: Int = 2560,
        validLen: Int = seqLen,
        targetId: String = "z_image_turbo",
        targetEncoderId: String = "Qwen/Qwen3-4B",
        sourceLayer: Int = -2,
        donorTapSpec: String,
        keyVersionSha256: String,
        maxPacketBytes: Int = MAX_PACKET_BYTES,
    ): ByteArray {
        require(seqLen >= 1 && dim >= 1) { "Invalid shape [$seqLen, $dim]" }
        require(validLen in 1..seqLen) { "Invalid valid_len=$validLen for seq_len=$seqLen" }
        val expectedBytes = seqLen * dim * 2
        require(fp16PayloadBytes.size == expectedBytes) {
            "Payload byte count ${fp16PayloadBytes.size} != $expectedBytes"
        }
        require(allFp16Finite(fp16PayloadBytes)) {
            "Non-finite FP16 values in Voltron conditioning tensor"
        }
        val payloadSha = sha256Hex(fp16PayloadBytes)
        // Canonical sorted-key JSON matching Python json.dumps(header, sort_keys=True, separators=(",", ":"))
        val headerJson = buildString(512) {
            append("{\"dim\":").append(dim)
            append(",\"donor_forbidden_coord_d2027_zero_masked\":true")
            append(",\"donor_tap_spec\":"); MiniJson.appendString(this, donorTapSpec)
            append(",\"dtype\":\"fp16\"")
            append(",\"key_version_sha256\":"); MiniJson.appendString(this, keyVersionSha256)
            append(",\"layout\":\"row_major\"")
            append(",\"payload_nbytes\":").append(fp16PayloadBytes.size)
            append(",\"payload_sha256\":"); MiniJson.appendString(this, payloadSha)
            append(",\"pre_cap_embedder\":true")
            append(",\"schema_version\":"); MiniJson.appendString(this, SCHEMA_VERSION)
            append(",\"seq_len\":").append(seqLen)
            append(",\"shape\":[").append(seqLen).append(',').append(dim).append(']')
            append(",\"source_layer\":").append(sourceLayer)
            append(",\"target_encoder_id\":"); MiniJson.appendString(this, targetEncoderId)
            append(",\"target_id\":"); MiniJson.appendString(this, targetId)
            append(",\"valid_len\":").append(validLen)
            append('}')
        }
        val headerBytes = headerJson.toByteArray(Charsets.UTF_8)
        val totalLen = 10 + headerBytes.size + fp16PayloadBytes.size
        require(totalLen <= maxPacketBytes) {
            "Voltron packet size $totalLen B exceeds $maxPacketBytes B cap"
        }
        val out = ByteArrayOutputStream(totalLen)
        out.write(MAGIC)
        val prefix = ByteBuffer.allocate(6).order(ByteOrder.LITTLE_ENDIAN)
            .putShort(VERSION.toShort())
            .putInt(headerBytes.size)
            .array()
        out.write(prefix)
        out.write(headerBytes)
        out.write(fp16PayloadBytes)
        return out.toByteArray()
    }

    /**
     * Fail-closed decoder + SHA-256 + finiteness verifier for `VPKE` v1 packets.
     * Throws IllegalArgumentException on any protocol, size, SHA-256, shape, or finiteness violation.
     */
    fun unpackAndVerify(
        packet: ByteArray,
        maxPacketBytes: Int = MAX_PACKET_BYTES,
        expectedDim: Int? = null,
    ): VpkeDecodedPacket {
        require(packet.size <= maxPacketBytes) {
            "Packet length ${packet.size} exceeds cap $maxPacketBytes"
        }
        require(packet.size >= 10 && hasVpkeMagic(packet)) {
            "Invalid VPKE packet magic"
        }
        val bb = ByteBuffer.wrap(packet, 4, 6).order(ByteOrder.LITTLE_ENDIAN)
        val ver = bb.short.toInt() and 0xffff
        val hlen = bb.int
        require(ver == VERSION) { "Unsupported VPKE version $ver" }
        require(hlen > 0 && 10L + hlen.toLong() <= packet.size.toLong()) {
            "Truncated VPKE header"
        }
        val headerStr = String(packet, 10, hlen, Charsets.UTF_8)
        val obj = MiniJson.parseObject(headerStr)
        val schemaVer = (obj["schema_version"] as? String).orEmpty()
        require(schemaVer == SCHEMA_VERSION) { "Unsupported VPKE schema_version: $schemaVer" }
        val dtype = (obj["dtype"] as? String).orEmpty()
        require(dtype == "fp16") { "Unsupported VPKE dtype: $dtype" }
        val seqLen = (obj["seq_len"] as? Number)?.toInt() ?: throw IllegalArgumentException("Missing seq_len")
        val validLen = (obj["valid_len"] as? Number)?.toInt() ?: seqLen
        val dim = (obj["dim"] as? Number)?.toInt() ?: throw IllegalArgumentException("Missing dim")
        require(seqLen >= 1 && dim >= 1 && validLen in 1..seqLen) {
            "Invalid VPKE dimensions seq_len=$seqLen valid_len=$validLen dim=$dim"
        }
        if (expectedDim != null) {
            require(dim == expectedDim) { "Expected dim=$expectedDim, got $dim" }
        }
        val expectedNbytes = (obj["payload_nbytes"] as? Number)?.toInt()
            ?: throw IllegalArgumentException("Missing payload_nbytes")
        val expectedSha = (obj["payload_sha256"] as? String).orEmpty()
        val payload = packet.copyOfRange(10 + hlen, packet.size)
        require(payload.size == expectedNbytes) {
            "Payload length mismatch: ${payload.size} != $expectedNbytes"
        }
        require(payload.size == seqLen * dim * 2) {
            "Payload byte count ${payload.size} != $seqLen*$dim*2"
        }
        val obsSha = sha256Hex(payload)
        require(obsSha == expectedSha) {
            "Payload SHA-256 mismatch: $obsSha != $expectedSha"
        }
        require(allFp16Finite(payload)) {
            "Decoded VPKE payload contains non-finite values"
        }
        val hdr = VpkeHeader(
            schemaVersion = schemaVer,
            targetId = (obj["target_id"] as? String).orEmpty(),
            targetEncoderId = (obj["target_encoder_id"] as? String).orEmpty(),
            sourceLayer = (obj["source_layer"] as? Number)?.toInt() ?: -2,
            preCapEmbedder = (obj["pre_cap_embedder"] as? Boolean) ?: true,
            dtype = dtype,
            layout = (obj["layout"] as? String).orEmpty().ifBlank { "row_major" },
            seqLen = seqLen,
            validLen = validLen,
            dim = dim,
            donorTapSpec = (obj["donor_tap_spec"] as? String).orEmpty(),
            donorForbiddenCoordD2027ZeroMasked = (obj["donor_forbidden_coord_d2027_zero_masked"] as? Boolean) ?: false,
            keyVersionSha256 = (obj["key_version_sha256"] as? String).orEmpty(),
            payloadNbytes = expectedNbytes,
            payloadSha256 = expectedSha,
        )
        return VpkeDecodedPacket(
            header = hdr,
            fp16PayloadBytes = payload,
            packetSha256 = sha256Hex(packet),
        )
    }
}
