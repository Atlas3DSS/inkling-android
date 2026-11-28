package com.atlas3d.inkling.mobile.data

import java.io.File
import java.io.FileOutputStream

enum class ChatRole {
    USER,
    ASSISTANT;

    companion object {
        fun fromWire(value: String): ChatRole =
            if (value.equals("USER", ignoreCase = true)) USER else ASSISTANT
    }
}

data class ChatMessage(
    val id: String,
    val role: ChatRole,
    val text: String,
    val attachmentUri: String? = null,
    val thinkingSummary: String? = null,
    val thinkingTrace: String? = null,
    val copilotNarration: String? = null,
    val fastPreview: String? = null,
    val timestampMs: Long = System.currentTimeMillis(),
)

data class ConversationRecord(
    val id: String,
    val title: String,
    val updatedAtMs: Long,
    val thinkingMode: ThinkingMode,
    val kvCheckpointPath: String?,
    val kvCursorPos: Int,
    val messages: List<ChatMessage>,
)

data class ConversationStoreSnapshot(
    val activeConversationId: String,
    val conversations: List<ConversationRecord>,
)

/**
 * Atomic JSON conversation store with KV checkpoint cursor metadata (`kv_ckpt_v1`).
 * Implemented in pure Kotlin so JVM unit tests run with zero Android framework mocks.
 */
class ConversationStore(private val storageFile: File) {

    @Synchronized
    fun load(): ConversationStoreSnapshot {
        if (!storageFile.isFile) {
            return createDefaultSnapshot()
        }
        return runCatching {
            val raw = storageFile.readText(Charsets.UTF_8)
            val parsed = JsonCodec.parseObject(raw)
            decodeSnapshot(parsed)
        }.getOrElse {
            createDefaultSnapshot()
        }
    }

    @Synchronized
    fun save(snapshot: ConversationStoreSnapshot) {
        val parent = storageFile.parentFile
        if (parent != null && !parent.exists()) {
            parent.mkdirs()
        }
        val encoded = encodeSnapshot(snapshot)
        val tmpFile = File(
            parent ?: File("."),
            "${storageFile.name}.tmp.${System.nanoTime()}"
        )
        FileOutputStream(tmpFile).use { fos ->
            fos.write(encoded.toByteArray(Charsets.UTF_8))
            fos.flush()
            runCatching { fos.fd.sync() }
        }
        if (storageFile.exists() && !tmpFile.renameTo(storageFile)) {
            storageFile.delete()
            if (!tmpFile.renameTo(storageFile)) {
                tmpFile.copyTo(storageFile, overwrite = true)
                tmpFile.delete()
            }
        } else if (!storageFile.exists() && !tmpFile.renameTo(storageFile)) {
            tmpFile.copyTo(storageFile, overwrite = true)
            tmpFile.delete()
        }
    }

    fun newConversation(nowMs: Long = System.currentTimeMillis()): ConversationRecord =
        ConversationRecord(
            id = "conv-$nowMs-${nowMs and 0xFFFF}",
            title = "New Chat",
            updatedAtMs = nowMs,
            thinkingMode = ThinkingMode.LOW,
            kvCheckpointPath = null,
            kvCursorPos = 0,
            messages = emptyList(),
        )

    private fun createDefaultSnapshot(): ConversationStoreSnapshot {
        val initial = newConversation()
        return ConversationStoreSnapshot(
            activeConversationId = initial.id,
            conversations = listOf(initial),
        )
    }

    private fun encodeSnapshot(snapshot: ConversationStoreSnapshot): String {
        val sb = StringBuilder(2048)
        sb.append('{')
        sb.append("\"schema\":1,")
        sb.append("\"activeId\":"); JsonCodec.appendString(sb, snapshot.activeConversationId); sb.append(',')
        sb.append("\"conversations\":[")
        snapshot.conversations.forEachIndexed { idx, conv ->
            if (idx > 0) sb.append(',')
            sb.append('{')
            sb.append("\"id\":"); JsonCodec.appendString(sb, conv.id); sb.append(',')
            sb.append("\"title\":"); JsonCodec.appendString(sb, conv.title); sb.append(',')
            sb.append("\"updatedAtMs\":").append(conv.updatedAtMs).append(',')
            sb.append("\"thinkingMode\":"); JsonCodec.appendString(sb, conv.thinkingMode.name); sb.append(',')
            sb.append("\"kvCheckpointPath\":")
            if (conv.kvCheckpointPath == null) sb.append("null") else JsonCodec.appendString(sb, conv.kvCheckpointPath)
            sb.append(',')
            sb.append("\"kvCursorPos\":").append(conv.kvCursorPos).append(',')
            sb.append("\"messages\":[")
            conv.messages.forEachIndexed { mIdx, msg ->
                if (mIdx > 0) sb.append(',')
                sb.append('{')
                sb.append("\"id\":"); JsonCodec.appendString(sb, msg.id); sb.append(',')
                sb.append("\"role\":"); JsonCodec.appendString(sb, msg.role.name); sb.append(',')
                sb.append("\"text\":"); JsonCodec.appendString(sb, msg.text); sb.append(',')
                sb.append("\"attachmentUri\":")
                if (msg.attachmentUri == null) sb.append("null") else JsonCodec.appendString(sb, msg.attachmentUri)
                sb.append(',')
                sb.append("\"thinkingSummary\":")
                if (msg.thinkingSummary == null) sb.append("null") else JsonCodec.appendString(sb, msg.thinkingSummary)
                sb.append(',')
                sb.append("\"thinkingTrace\":")
                if (msg.thinkingTrace == null) sb.append("null") else JsonCodec.appendString(sb, msg.thinkingTrace)
                sb.append(',')
                sb.append("\"copilotNarration\":")
                if (msg.copilotNarration == null) sb.append("null") else JsonCodec.appendString(sb, msg.copilotNarration)
                sb.append(',')
                sb.append("\"fastPreview\":")
                if (msg.fastPreview == null) sb.append("null") else JsonCodec.appendString(sb, msg.fastPreview)
                sb.append(',')
                sb.append("\"timestampMs\":").append(msg.timestampMs)
                sb.append('}')
            }
            sb.append(']')
            sb.append('}')
        }
        sb.append("]}")
        return sb.toString()
    }

    @Suppress("UNCHECKED_CAST")
    private fun decodeSnapshot(root: Map<String, Any?>): ConversationStoreSnapshot {
        val rawConvs = root["conversations"] as? List<Map<String, Any?>> ?: emptyList()
        val conversations = rawConvs.mapNotNull { c ->
            val id = c["id"] as? String ?: return@mapNotNull null
            val title = (c["title"] as? String).orEmpty().ifBlank { "Saved Chat" }
            val updatedAtMs = (c["updatedAtMs"] as? Number)?.toLong() ?: 0L
            val thinking = ThinkingMode.fromName(c["thinkingMode"] as? String)
            val kvPath = c["kvCheckpointPath"] as? String
            val kvPos = (c["kvCursorPos"] as? Number)?.toInt() ?: 0
            val rawMsgs = c["messages"] as? List<Map<String, Any?>> ?: emptyList()
            val msgs = rawMsgs.mapNotNull { m ->
                val mid = m["id"] as? String ?: return@mapNotNull null
                ChatMessage(
                    id = mid,
                    role = ChatRole.fromWire((m["role"] as? String).orEmpty()),
                    text = (m["text"] as? String).orEmpty(),
                    attachmentUri = m["attachmentUri"] as? String,
                    thinkingSummary = m["thinkingSummary"] as? String,
                    thinkingTrace = m["thinkingTrace"] as? String,
                    copilotNarration = m["copilotNarration"] as? String,
                    fastPreview = m["fastPreview"] as? String,
                    timestampMs = (m["timestampMs"] as? Number)?.toLong() ?: 0L,
                )
            }
            ConversationRecord(
                id = id,
                title = title,
                updatedAtMs = updatedAtMs,
                thinkingMode = thinking,
                kvCheckpointPath = kvPath,
                kvCursorPos = kvPos,
                messages = msgs,
            )
        }.sortedByDescending { it.updatedAtMs }
        if (conversations.isEmpty()) {
            return createDefaultSnapshot()
        }
        val activeId = (root["activeId"] as? String)
            ?.takeIf { candidate -> conversations.any { it.id == candidate } }
            ?: conversations.first().id
        return ConversationStoreSnapshot(activeId, conversations)
    }
}

private object JsonCodec {
    fun appendString(sb: StringBuilder, value: String) {
        sb.append('"')
        for (ch in value) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\u000C' -> sb.append("\\f")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> {
                    if (ch.code < 0x20) {
                        sb.append("\\u").append(ch.code.toString(16).padStart(4, '0'))
                    } else {
                        sb.append(ch)
                    }
                }
            }
        }
        sb.append('"')
    }

    @Suppress("UNCHECKED_CAST")
    fun parseObject(json: String): Map<String, Any?> {
        val p = Parser(json)
        val v = p.readValue()
        return v as? Map<String, Any?> ?: emptyMap()
    }

    private class Parser(private val s: String) {
        private var pos = 0

        fun readValue(): Any? {
            skipWs()
            if (pos >= s.length) error("Unexpected EOF")
            return when (s[pos]) {
                '{' -> readObject()
                '[' -> readArray()
                '"' -> readString()
                't', 'f' -> readBoolean()
                'n' -> readNull()
                else -> readNumber()
            }
        }

        private fun readObject(): Map<String, Any?> {
            pos++ // '{'
            val map = LinkedHashMap<String, Any?>()
            skipWs()
            if (pos < s.length && s[pos] == '}') {
                pos++
                return map
            }
            while (pos < s.length) {
                skipWs()
                val key = readString()
                skipWs()
                require(pos < s.length && s[pos] == ':')
                pos++
                map[key] = readValue()
                skipWs()
                if (pos < s.length && s[pos] == ',') {
                    pos++
                } else {
                    break
                }
            }
            require(pos < s.length && s[pos] == '}')
            pos++
            return map
        }

        private fun readArray(): List<Any?> {
            pos++ // '['
            val list = ArrayList<Any?>()
            skipWs()
            if (pos < s.length && s[pos] == ']') {
                pos++
                return list
            }
            while (pos < s.length) {
                list.add(readValue())
                skipWs()
                if (pos < s.length && s[pos] == ',') {
                    pos++
                } else {
                    break
                }
            }
            require(pos < s.length && s[pos] == ']')
            pos++
            return list
        }

        private fun readString(): String {
            require(s[pos] == '"')
            pos++
            val sb = StringBuilder()
            while (pos < s.length) {
                val c = s[pos++]
                if (c == '"') return sb.toString()
                if (c == '\\' && pos < s.length) {
                    val esc = s[pos++]
                    when (esc) {
                        '"', '\\', '/' -> sb.append(esc)
                        'b' -> sb.append('\b')
                        'f' -> sb.append('\u000C')
                        'n' -> sb.append('\n')
                        'r' -> sb.append('\r')
                        't' -> sb.append('\t')
                        'u' -> {
                            val hex = s.substring(pos, pos + 4)
                            pos += 4
                            sb.append(hex.toInt(16).toChar())
                        }
                        else -> sb.append(esc)
                    }
                } else {
                    sb.append(c)
                }
            }
            error("Unterminated string")
        }

        private fun readBoolean(): Boolean {
            return if (s.startsWith("true", pos)) {
                pos += 4
                true
            } else {
                require(s.startsWith("false", pos))
                pos += 5
                false
            }
        }

        private fun readNull(): Any? {
            require(s.startsWith("null", pos))
            pos += 4
            return null
        }

        private fun readNumber(): Number {
            val start = pos
            while (pos < s.length && (s[pos] in '0'..'9' || s[pos] in listOf('-', '+', '.', 'e', 'E'))) {
                pos++
            }
            val token = s.substring(start, pos)
            return if (token.contains('.') || token.contains('e') || token.contains('E')) {
                token.toDouble()
            } else {
                token.toLong()
            }
        }

        private fun skipWs() {
            while (pos < s.length && s[pos].isWhitespace()) pos++
        }
    }
}
