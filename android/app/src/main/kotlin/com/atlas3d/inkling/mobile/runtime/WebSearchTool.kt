package com.atlas3d.inkling.mobile.runtime

import java.io.BufferedReader
import java.io.InputStreamReader
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

data class WebSearchResultItem(
    val source: String,
    val title: String,
    val snippet: String,
    val url: String = "",
    val publishedAt: String = "",
)

data class WebSearchResponse(
    val query: String,
    val ok: Boolean,
    val items: List<WebSearchResultItem>,
    val formattedForModel: String,
    val error: String = "",
)

/**
 * Host-side direct public web search tool invoked only when Inkling-2-Mini emits a native
 * `web_search` tool call. Connects directly from the device to public Wikipedia MediaWiki Search
 * and Google News RSS endpoints (zero Atlas cloud servers, zero API keys, zero telemetry).
 */
class WebSearchTool(
    private val wikipediaApiBase: String = "https://en.wikipedia.org/w/api.php",
    private val newsRssBase: String = "https://news.google.com/rss/search",
    private val connectTimeoutMs: Int = 5_000,
    private val readTimeoutMs: Int = 7_000,
) {
    fun search(rawQuery: String): WebSearchResponse {
        val query = rawQuery.trim().replace(Regex("\\s+"), " ").take(200)
        if (query.isEmpty()) {
            return WebSearchResponse(
                query = "",
                ok = false,
                items = emptyList(),
                formattedForModel = "Web search error: empty query.",
                error = "empty query",
            )
        }

        val wikiRef = AtomicReference<Result<List<WebSearchResultItem>>>()
        val newsRef = AtomicReference<Result<List<WebSearchResultItem>>>()
        val latch = CountDownLatch(2)

        Thread {
            try {
                wikiRef.set(runCatching { fetchWikipedia(query) })
            } finally {
                latch.countDown()
            }
        }.apply {
            isDaemon = true
            start()
        }

        Thread {
            try {
                newsRef.set(runCatching { fetchNewsRss(query) })
            } finally {
                latch.countDown()
            }
        }.apply {
            isDaemon = true
            start()
        }

        latch.await((connectTimeoutMs + readTimeoutMs + 2_000).toLong(), TimeUnit.MILLISECONDS)

        val wikiItems = wikiRef.get()?.getOrNull().orEmpty()
        val newsItems = newsRef.get()?.getOrNull().orEmpty()
        val combined = mutableListOf<WebSearchResultItem>()
        combined.addAll(wikiItems.take(1))
        combined.addAll(newsItems.take(2))

        if (combined.isEmpty()) {
            val wikiErr = wikiRef.get()?.exceptionOrNull()?.message
            val newsErr = newsRef.get()?.exceptionOrNull()?.message
            val errMsg = listOfNotNull(wikiErr, newsErr).distinct().joinToString("; ")
                .ifBlank { "no matching public results returned" }
            val hasNetworkErr = wikiErr != null && newsErr != null
            val formatted = if (hasNetworkErr) {
                "Web search unavailable (network error: $errMsg). Tell the user live web search could not reach the internet."
            } else {
                "No web search results found for \"$query\"."
            }
            return WebSearchResponse(
                query = query,
                ok = !hasNetworkErr,
                items = emptyList(),
                formattedForModel = formatted,
                error = errMsg,
            )
        }

        val formatted = formatResultsForModel(query, combined)
        return WebSearchResponse(
            query = query,
            ok = true,
            items = combined,
            formattedForModel = formatted,
        )
    }

    private fun fetchWikipedia(query: String): List<WebSearchResultItem> {
        val enc = URLEncoder.encode(query, "UTF-8")
        val sep = if (wikipediaApiBase.contains('?')) "&" else "?"
        val url = "${wikipediaApiBase}${sep}action=query&generator=search&gsrsearch=$enc&gsrlimit=3" +
            "&prop=extracts&exintro=1&explaintext=1&exchars=750&format=json&utf8=1"
        val body = httpGetText(url)
        return parseWikipediaJson(body)
    }

    private fun fetchNewsRss(query: String): List<WebSearchResultItem> {
        val enc = URLEncoder.encode(query, "UTF-8")
        val sep = if (newsRssBase.contains('?')) "&" else "?"
        val url = "${newsRssBase}${sep}q=$enc&hl=en-US&gl=US&ceid=US:en"
        val body = httpGetText(url)
        return parseNewsRssXml(body)
    }

    private fun httpGetText(urlStr: String): String {
        val conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            instanceFollowRedirects = true
            connectTimeout = connectTimeoutMs
            readTimeout = readTimeoutMs
            setRequestProperty("User-Agent", USER_AGENT)
            setRequestProperty("Accept", "application/json, application/rss+xml, application/xml, text/xml;q=0.9")
        }
        try {
            val code = conn.responseCode
            if (code !in 200..299) {
                error("HTTP $code")
            }
            val sb = StringBuilder(4096)
            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                val buf = CharArray(4096)
                var total = 0
                while (total < MAX_HTTP_CHARS) {
                    val n = reader.read(buf, 0, minOf(buf.size, MAX_HTTP_CHARS - total))
                    if (n <= 0) break
                    sb.append(buf, 0, n)
                    total += n
                }
            }
            return sb.toString()
        } finally {
            conn.disconnect()
        }
    }

    companion object {
        const val TOOL_NAME = "web_search"
        private const val USER_AGENT = "AtlasInkling/1.0 (Android; on-device assistant)"
        private const val MAX_HTTP_CHARS = 96_000
        private const val MAX_MODEL_RESULT_CHARS = 950

        val TOOLS_SCHEMA_JSON: String =
            """[{"type":"function","function":{"name":"$TOOL_NAME","description":"Search Wikipedia and news for recent events, sports results, or live facts.","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}}}]"""

        fun buildSystemPrompt(localDateIso: String): String =
            "Today is $localDateIso. Use `$TOOL_NAME` for recent events, sports/news, or facts you cannot verify from memory (resolve relative dates like 'last year' using today's date), then answer concisely."

        fun extractQueryFromArguments(argumentsJson: String): String {
            val trimmed = argumentsJson.trim()
            if (trimmed.isEmpty()) return ""
            val parsed = runCatching { MiniJson.parseObject(trimmed) }.getOrNull() ?: return ""
            val direct = (parsed["query"] as? String)
                ?: (parsed["q"] as? String)
                ?: (parsed["search_query"] as? String)
            return direct?.trim()?.take(200).orEmpty()
        }

        @Suppress("UNCHECKED_CAST")
        internal fun parseWikipediaJson(json: String): List<WebSearchResultItem> {
            val root = runCatching { MiniJson.parseObject(json) }.getOrNull() ?: return emptyList()
            val queryObj = root["query"] as? Map<String, Any?> ?: return emptyList()
            val pages = queryObj["pages"] as? Map<String, Any?> ?: return emptyList()
            val ranked = mutableListOf<Pair<Int, WebSearchResultItem>>()
            for ((_, rawPage) in pages) {
                val p = rawPage as? Map<String, Any?> ?: continue
                val title = (p["title"] as? String)?.trim().orEmpty()
                val extract = (p["extract"] as? String)
                    ?.replace(Regex("\\s+"), " ")
                    ?.trim()
                    .orEmpty()
                if (title.isEmpty() || extract.isEmpty()) continue
                val idx = (p["index"] as? Number)?.toInt() ?: Int.MAX_VALUE
                val pageUrl = "https://en.wikipedia.org/wiki/${title.replace(' ', '_')}"
                ranked.add(
                    idx to WebSearchResultItem(
                        source = "Wikipedia",
                        title = title,
                        snippet = extract.take(620),
                        url = pageUrl,
                    )
                )
            }
            return ranked.sortedBy { it.first }.map { it.second }
        }

        internal fun parseNewsRssXml(xml: String): List<WebSearchResultItem> {
            val items = mutableListOf<WebSearchResultItem>()
            var pos = 0
            while (items.size < 6) {
                val start = xml.indexOf("<item>", pos)
                if (start < 0) break
                val end = xml.indexOf("</item>", start)
                if (end < 0) break
                val block = xml.substring(start + 6, end)
                pos = end + 7
                val title = unescapeXml(extractXmlTag(block, "title")).trim()
                if (title.isEmpty()) continue
                val pubDate = unescapeXml(extractXmlTag(block, "pubDate")).trim()
                val source = unescapeXml(extractXmlTag(block, "source")).trim().ifEmpty { "News" }
                val link = unescapeXml(extractXmlTag(block, "link")).trim()
                items.add(
                    WebSearchResultItem(
                        source = source,
                        title = title,
                        snippet = title,
                        url = link,
                        publishedAt = pubDate,
                    )
                )
            }
            return items
        }

        private fun extractXmlTag(block: String, tag: String): String {
            val openStart = block.indexOf("<$tag")
            if (openStart < 0) return ""
            val openEnd = block.indexOf('>', openStart)
            if (openEnd < 0) return ""
            val closeStart = block.indexOf("</$tag>", openEnd + 1)
            if (closeStart < 0) return ""
            var inner = block.substring(openEnd + 1, closeStart)
            if (inner.startsWith("<![CDATA[") && inner.endsWith("]]>")) {
                inner = inner.substring(9, inner.length - 3)
            }
            return inner
        }

        private fun unescapeXml(raw: String): String = raw
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&apos;", "'")

        internal fun formatResultsForModel(query: String, items: List<WebSearchResultItem>): String {
            val sb = StringBuilder(MAX_MODEL_RESULT_CHARS)
            sb.append("Web search results for \"").append(query).append("\":\n")
            for ((idx, item) in items.withIndex()) {
                val entry = buildString {
                    append("[").append(idx + 1).append("] ")
                    append("(").append(item.source)
                    if (item.publishedAt.isNotBlank()) {
                        append(", ").append(item.publishedAt)
                    }
                    append(") ").append(item.title)
                    if (item.snippet.isNotBlank() && item.snippet != item.title) {
                        append("\n").append(item.snippet)
                    }
                    append('\n')
                }
                if (sb.length + entry.length > MAX_MODEL_RESULT_CHARS && idx > 0) break
                sb.append(entry)
            }
            return sb.toString().trim()
        }
    }
}
