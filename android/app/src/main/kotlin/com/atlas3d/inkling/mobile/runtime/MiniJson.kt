package com.atlas3d.inkling.mobile.runtime

/**
 * Pure-Kotlin JSON helper (zero Android framework dependency) so JVM unit tests run
 * without mockable `org.json` stubs.
 */
internal object MiniJson {
    fun appendString(sb: StringBuilder, value: String) {
        sb.append('"')
        for (ch in value) {
            when (ch) {
                '"' -> sb.append("\\\"")
                '\\' -> sb.append("\\\\")
                '\b' -> sb.append("\\b")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> {
                    if (ch.code < 0x20) {
                        sb.append("\\u%04x".format(ch.code))
                    } else {
                        sb.append(ch)
                    }
                }
            }
        }
        sb.append('"')
    }

    fun encodeMessagesJson(messages: List<Pair<String, String>>): String = buildString {
        append('[')
        messages.forEachIndexed { idx, (role, content) ->
            if (idx > 0) append(',')
            append("{\"role\":")
            appendString(this, role)
            append(",\"content\":")
            appendString(this, content)
            append('}')
        }
        append(']')
    }

    fun encodeChatMessagesJson(messages: List<ChatWireMessage>): String = buildString {
        append('[')
        messages.forEachIndexed { idx, msg ->
            if (idx > 0) append(',')
            append("{\"role\":")
            appendString(this, msg.role)
            if (msg.content != null) {
                append(",\"content\":")
                appendString(this, msg.content)
            }
            if (!msg.name.isNullOrEmpty()) {
                append(",\"name\":")
                appendString(this, msg.name)
            }
            if (!msg.toolCallId.isNullOrEmpty()) {
                append(",\"tool_call_id\":")
                appendString(this, msg.toolCallId)
            }
            if (msg.toolCalls.isNotEmpty()) {
                append(",\"tool_calls\":[")
                msg.toolCalls.forEachIndexed { tIdx, tc ->
                    if (tIdx > 0) append(',')
                    append("{\"id\":")
                    appendString(this, tc.id)
                    append(",\"type\":\"function\",\"function\":{\"name\":")
                    appendString(this, tc.name)
                    append(",\"arguments\":")
                    appendString(this, tc.argumentsJson.ifBlank { "{}" })
                    append("}}")
                }
                append(']')
            }
            append('}')
        }
        append(']')
    }

    fun parseObject(json: String): Map<String, Any?> {
        val p = Parser(json)
        val obj = p.readObject()
        p.skipWs()
        return obj
    }

    private class Parser(private val s: String) {
        private var i = 0

        fun skipWs() {
            while (i < s.length && s[i].isWhitespace()) i++
        }

        private fun expect(ch: Char) {
            skipWs()
            if (i >= s.length || s[i] != ch) {
                error("Expected '$ch' at $i")
            }
            i++
        }

        fun readObject(): Map<String, Any?> {
            expect('{')
            skipWs()
            val map = linkedMapOf<String, Any?>()
            if (i < s.length && s[i] == '}') {
                i++
                return map
            }
            while (i < s.length) {
                val k = readString()
                expect(':')
                val v = readValue()
                map[k] = v
                skipWs()
                if (i < s.length && s[i] == ',') {
                    i++
                } else {
                    break
                }
            }
            expect('}')
            return map
        }

        private fun readArray(): List<Any?> {
            expect('[')
            skipWs()
            val list = mutableListOf<Any?>()
            if (i < s.length && s[i] == ']') {
                i++
                return list
            }
            while (i < s.length) {
                list.add(readValue())
                skipWs()
                if (i < s.length && s[i] == ',') {
                    i++
                } else {
                    break
                }
            }
            expect(']')
            return list
        }

        private fun readValue(): Any? {
            skipWs()
            if (i >= s.length) error("Unexpected EOF")
            return when (s[i]) {
                '{' -> readObject()
                '[' -> readArray()
                '"' -> readString()
                't' -> {
                    if (!s.startsWith("true", i)) error("Invalid true at $i")
                    i += 4
                    true
                }
                'f' -> {
                    if (!s.startsWith("false", i)) error("Invalid false at $i")
                    i += 5
                    false
                }
                'n' -> {
                    if (!s.startsWith("null", i)) error("Invalid null at $i")
                    i += 4
                    null
                }
                else -> readNumber()
            }
        }

        private fun readString(): String {
            expect('"')
            val sb = StringBuilder()
            while (i < s.length) {
                val c = s[i++]
                when (c) {
                    '"' -> return sb.toString()
                    '\\' -> {
                        if (i >= s.length) error("Unterminated escape")
                        when (val esc = s[i++]) {
                            '"' -> sb.append('"')
                            '\\' -> sb.append('\\')
                            '/' -> sb.append('/')
                            'b' -> sb.append('\b')
                            'n' -> sb.append('\n')
                            'r' -> sb.append('\r')
                            't' -> sb.append('\t')
                            'u' -> {
                                val hex = s.substring(i, minOf(i + 4, s.length))
                                if (hex.length < 4) error("Invalid unicode escape")
                                sb.append(hex.toInt(16).toChar())
                                i += 4
                            }
                            else -> sb.append(esc)
                        }
                    }
                    else -> sb.append(c)
                }
            }
            error("Unterminated string")
        }

        private fun readNumber(): Number {
            skipWs()
            val start = i
            if (i < s.length && s[i] == '-') i++
            var isFloat = false
            while (i < s.length) {
                val c = s[i]
                if (c in '0'..'9') {
                    i++
                } else if (c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-') {
                    if (c == '-' && i == start) break
                    isFloat = true
                    i++
                } else {
                    break
                }
            }
            val token = s.substring(start, i)
            return if (isFloat) token.toDouble() else token.toLong()
        }
    }
}
