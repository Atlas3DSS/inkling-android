package com.atlas3d.inkling.mobile.runtime

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.net.nsd.NsdManager
import android.net.nsd.NsdServiceInfo
import android.net.wifi.WifiManager
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.provider.Settings
import android.util.Log
import com.atlas3d.inkling.mobile.data.ThinkingMode
import com.atlas3d.inkling.mobile.service.InklingInferenceService
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.io.BufferedReader
import java.io.ByteArrayOutputStream
import java.io.InputStreamReader
import java.io.OutputStream
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.HttpURLConnection
import java.net.Inet4Address
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.net.URL
import java.security.MessageDigest
import java.util.Base64
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.zip.CRC32
import java.util.zip.Deflater
import kotlin.math.PI
import kotlin.math.roundToInt
import kotlin.math.sin

enum class VoltronDeviceClass(val label: String) {
    PHONE("Phone"),
    TABLET("Tablet"),
    DESKTOP_GPU("Home GPU");

    companion object {
        fun fromWire(raw: String?): VoltronDeviceClass =
            entries.firstOrNull { it.name.equals(raw, ignoreCase = true) } ?: PHONE
    }
}

enum class VoltronThermalLevel(val severity: Int, val label: String) {
    NOMINAL(0, "Cool"),
    LIGHT(1, "Warm"),
    MODERATE(2, "Hot"),
    SEVERE(3, "Throttling");

    companion object {
        fun fromWire(raw: String?): VoltronThermalLevel =
            entries.firstOrNull { it.name.equals(raw, ignoreCase = true) } ?: NOMINAL

        fun fromAndroidThermalStatus(status: Int): VoltronThermalLevel = when {
            status >= PowerManager.THERMAL_STATUS_SEVERE -> SEVERE
            status >= PowerManager.THERMAL_STATUS_MODERATE -> MODERATE
            status >= PowerManager.THERMAL_STATUS_LIGHT -> LIGHT
            else -> NOMINAL
        }
    }
}

enum class VoltronRole(val label: String, val shortTag: String) {
    BRAIN_PRIMARY("Primary Brain (Inkling-2-Mini + Plato Key)", "Brain"),
    MEDIA_ARTIST("Local Artist (Image / Visual Studio)", "Artist"),
    MEDIA_BAND("Local Band (Music / Sound Studio)", "Band"),
    FAST_TALKER_VOICE("Fast Talker + Voice (0.8B / Ears / TTS)", "Voice"),
    AVATAR_TV_CAST("Director Canvas + Avatar / TV Cast", "Director"),
    HOME_GPU_BURST("Home GPU Burst (Overmind / Generative)", "Home"),
}

enum class VoltronStudioTier(val minMobileNodes: Int, val label: String, val capabilities: String) {
    SOLO_BRAIN_VOICE(1, "Solo Studio", "Brain + Voice"),
    DUO_PLUS_ARTIST(2, "2-Device Studio", "Brain + Voice + Local Image/Art"),
    TRIO_PLUS_BAND(3, "3-Device Studio", "Brain + Artist + Band/Voice + Canvas"),
    SQUAD_FULL_STUDIO(4, "4+ Full Local Multimedia Studio", "Brain + Artist + Band/Voice + Director Canvas");

    companion object {
        fun forMobileCount(count: Int): VoltronStudioTier = when {
            count >= 4 -> SQUAD_FULL_STUDIO
            count == 3 -> TRIO_PLUS_BAND
            count == 2 -> DUO_PLUS_ARTIST
            else -> SOLO_BRAIN_VOICE
        }
    }
}

/**
 * Maps common Samsung / flagship Android hardware model codes to friendly marketing names
 * and compact chip labels so the Voltron Mesh UI stays human-readable without truncation.
 */
object VoltronDeviceNames {
    fun friendlyName(model: String, manufacturer: String = ""): String {
        val m = model.trim().uppercase()
        val mapped = when {
            m.startsWith("SM-S948") -> "Galaxy S26 Ultra"
            m.startsWith("SM-S947") -> "Galaxy S26"
            m.startsWith("SM-S942") -> "Galaxy S26+"
            m.startsWith("SM-S938") -> "Galaxy S25 Ultra"
            m.startsWith("SM-S936") -> "Galaxy S25+"
            m.startsWith("SM-S931") -> "Galaxy S25"
            m.startsWith("SM-S928") -> "Galaxy S24 Ultra"
            m.startsWith("SM-S926") -> "Galaxy S24+"
            m.startsWith("SM-S921") -> "Galaxy S24"
            m.startsWith("SM-S918") -> "Galaxy S23 Ultra"
            m.startsWith("SM-S916") -> "Galaxy S23+"
            m.startsWith("SM-S911") -> "Galaxy S23"
            m.startsWith("SM-X920") || m.startsWith("SM-X926") -> "Galaxy Tab S10 Ultra"
            m.startsWith("SM-X820") || m.startsWith("SM-X826") -> "Galaxy Tab S10+"
            m.startsWith("SM-X910") || m.startsWith("SM-X916") -> "Galaxy Tab S9 Ultra"
            m.startsWith("SM-X810") || m.startsWith("SM-X816") -> "Galaxy Tab S9+"
            m.startsWith("SM-X710") || m.startsWith("SM-X716") -> "Galaxy Tab S9"
            m.startsWith("SM-X900") || m.startsWith("SM-X906") -> "Galaxy Tab S8 Ultra"
            m.startsWith("SM-X800") || m.startsWith("SM-X806") -> "Galaxy Tab S8+"
            m.startsWith("SM-X700") || m.startsWith("SM-X706") -> "Galaxy Tab S8"
            else -> null
        }
        if (mapped != null) return mapped
        val brand = manufacturer.trim().replaceFirstChar { it.uppercase() }
        val raw = model.trim()
        return if (raw.isEmpty()) brand.ifBlank { "Android Device" }
        else if (brand.isNotEmpty() && !raw.startsWith(brand, ignoreCase = true)) "$brand $raw"
        else raw
    }

    fun shortTag(displayName: String, model: String = ""): String {
        val base = if (model.isNotBlank()) friendlyName(model) else displayName
        return base
            .replace("Samsung ", "", ignoreCase = true)
            .replace("Galaxy Tab ", "Tab ", ignoreCase = true)
            .replace("Galaxy ", "", ignoreCase = true)
            .replace(" Ultra", "U", ignoreCase = true)
            .trim()
            .ifBlank { displayName.take(10) }
            .take(10)
    }
}

data class VoltronNodeCapability(
    val nodeId: String,
    val displayName: String,
    val manufacturer: String,
    val model: String,
    val socModel: String,
    val deviceClass: VoltronDeviceClass,
    val totalRamMb: Int,
    val availRamMb: Int,
    val batteryPct: Int,
    val isCharging: Boolean,
    val thermal: VoltronThermalLevel,
    val hasVulkan: Boolean,
    val hasFastTalker: Boolean,
    val hasInklingMini: Boolean,
    val hasHomeGpu: Boolean = false,
    val hasImageWorker: Boolean = false,
    val hasMusicWorker: Boolean = false,
    val isSimulatedPeer: Boolean = false,
    val hostAddress: String = "",
    val port: Int = 0,
    val protocolVersion: String = PROTOCOL_VERSION,
    val lastSeenMs: Long = System.currentTimeMillis(),
) {
    fun toJson(): String = buildString(320) {
        append("{\"protocol\":"); MiniJson.appendString(this, protocolVersion)
        append(",\"nodeId\":"); MiniJson.appendString(this, nodeId)
        append(",\"displayName\":"); MiniJson.appendString(this, displayName)
        append(",\"manufacturer\":"); MiniJson.appendString(this, manufacturer)
        append(",\"model\":"); MiniJson.appendString(this, model)
        append(",\"socModel\":"); MiniJson.appendString(this, socModel)
        append(",\"deviceClass\":"); MiniJson.appendString(this, deviceClass.name)
        append(",\"totalRamMb\":").append(totalRamMb)
        append(",\"availRamMb\":").append(availRamMb)
        append(",\"batteryPct\":").append(batteryPct)
        append(",\"isCharging\":").append(isCharging)
        append(",\"thermal\":"); MiniJson.appendString(this, thermal.name)
        append(",\"hasVulkan\":").append(hasVulkan)
        append(",\"hasFastTalker\":").append(hasFastTalker)
        append(",\"hasInklingMini\":").append(hasInklingMini)
        append(",\"hasHomeGpu\":").append(hasHomeGpu)
        append(",\"hasImageWorker\":").append(hasImageWorker)
        append(",\"hasMusicWorker\":").append(hasMusicWorker)
        append(",\"isSimulatedPeer\":").append(isSimulatedPeer)
        append(",\"hostAddress\":"); MiniJson.appendString(this, hostAddress)
        append(",\"port\":").append(port)
        append(",\"lastSeenMs\":").append(lastSeenMs)
        append('}')
    }

    companion object {
        const val PROTOCOL_VERSION = "voltron-pq-v1"

        fun fromJson(raw: String): VoltronNodeCapability? = runCatching {
            val obj = MiniJson.parseObject(raw)
            val id = (obj["nodeId"] as? String)?.trim().orEmpty()
            if (id.isEmpty()) return null
            VoltronNodeCapability(
                nodeId = id,
                displayName = (obj["displayName"] as? String).orEmpty().ifBlank { id },
                manufacturer = (obj["manufacturer"] as? String).orEmpty(),
                model = (obj["model"] as? String).orEmpty(),
                socModel = (obj["socModel"] as? String).orEmpty(),
                deviceClass = VoltronDeviceClass.fromWire(obj["deviceClass"] as? String),
                totalRamMb = (obj["totalRamMb"] as? Number)?.toInt() ?: 0,
                availRamMb = (obj["availRamMb"] as? Number)?.toInt() ?: 0,
                batteryPct = (obj["batteryPct"] as? Number)?.toInt() ?: 100,
                isCharging = (obj["isCharging"] as? Boolean) ?: false,
                thermal = VoltronThermalLevel.fromWire(obj["thermal"] as? String),
                hasVulkan = (obj["hasVulkan"] as? Boolean) ?: false,
                hasFastTalker = (obj["hasFastTalker"] as? Boolean) ?: false,
                hasInklingMini = (obj["hasInklingMini"] as? Boolean) ?: false,
                hasHomeGpu = (obj["hasHomeGpu"] as? Boolean) ?: false,
                hasImageWorker = (obj["hasImageWorker"] as? Boolean) ?: false,
                hasMusicWorker = (obj["hasMusicWorker"] as? Boolean) ?: false,
                isSimulatedPeer = (obj["isSimulatedPeer"] as? Boolean) ?: false,
                hostAddress = (obj["hostAddress"] as? String).orEmpty(),
                port = (obj["port"] as? Number)?.toInt() ?: 0,
                protocolVersion = (obj["protocol"] as? String).orEmpty().ifBlank { PROTOCOL_VERSION },
                lastSeenMs = (obj["lastSeenMs"] as? Number)?.toLong() ?: System.currentTimeMillis(),
            )
        }.getOrNull()
    }
}

data class VoltronRoleAssignment(
    val role: VoltronRole,
    val nodeId: String,
    val nodeDisplayName: String,
    val reason: String,
)

data class VoltronArrayPlan(
    val hostNodeId: String,
    val localNodeId: String,
    val nodes: List<VoltronNodeCapability>,
    val assignments: List<VoltronRoleAssignment>,
    val topologySummary: String,
    val studioTier: VoltronStudioTier = VoltronStudioTier.SOLO_BRAIN_VOICE,
    val realMobileCount: Int = 0,
    val simulatedPeerCount: Int = 0,
) {
    fun rolesForNode(nodeId: String): List<VoltronRole> =
        assignments.filter { it.nodeId == nodeId }.map { it.role }

    fun nodeForRole(role: VoltronRole): VoltronNodeCapability? {
        val nid = assignments.firstOrNull { it.role == role }?.nodeId ?: return null
        return nodes.firstOrNull { it.nodeId == nid }
    }

    fun toJson(): String = buildString(1024) {
        append("{\"hostNodeId\":"); MiniJson.appendString(this, hostNodeId)
        append(",\"localNodeId\":"); MiniJson.appendString(this, localNodeId)
        append(",\"studioTier\":"); MiniJson.appendString(this, studioTier.name)
        append(",\"studioTierLabel\":"); MiniJson.appendString(this, studioTier.label)
        append(",\"studioCapabilities\":"); MiniJson.appendString(this, studioTier.capabilities)
        append(",\"realMobileCount\":").append(realMobileCount)
        append(",\"simulatedPeerCount\":").append(simulatedPeerCount)
        append(",\"topologySummary\":"); MiniJson.appendString(this, topologySummary)
        append(",\"assignments\":[")
        assignments.forEachIndexed { idx, a ->
            if (idx > 0) append(',')
            append("{\"role\":"); MiniJson.appendString(this, a.role.name)
            append(",\"shortTag\":"); MiniJson.appendString(this, a.role.shortTag)
            append(",\"nodeId\":"); MiniJson.appendString(this, a.nodeId)
            append(",\"nodeDisplayName\":"); MiniJson.appendString(this, a.nodeDisplayName)
            append(",\"reason\":"); MiniJson.appendString(this, a.reason)
            append('}')
        }
        append("],\"nodes\":[")
        nodes.forEachIndexed { idx, n ->
            if (idx > 0) append(',')
            append(n.toJson())
        }
        append("]}")
    }
}

/**
 * Pure-Kotlin peer-symmetric Voltron sharding planner (#914 + #872):
 * dynamically places Brain, Fast+Voice, Avatar/TV Cast, and Home GPU Burst across
 * nearby devices according to live SoC/GPU/RAM/battery/thermal telemetry.
 * Zero layer-by-layer Wi-Fi tensor parallelism: shards strictly along clean module boundaries.
 */
object VoltronRolePlanner {

    fun socGenerationBonus(socModel: String): Int {
        val s = socModel.trim().uppercase()
        return when {
            s.contains("SM8850") || s.contains("8 ELITE GEN 5") -> 520
            s.contains("SM8750") || s.contains("8 ELITE") -> 400
            s.contains("SM8650") || s.contains("8 GEN 3") -> 280
            s.contains("SM8550") || s.contains("8 GEN 2") -> 180
            s.contains("SM8450") || s.contains("8 GEN 1") -> 100
            else -> 0
        }
    }

    fun hostElectionScore(n: VoltronNodeCapability): Int {
        var score = 0
        score += when (n.deviceClass) {
            VoltronDeviceClass.DESKTOP_GPU -> 5000
            VoltronDeviceClass.TABLET -> 1400
            VoltronDeviceClass.PHONE -> 1200
        }
        if (n.hasHomeGpu) score += 2500
        if (n.hasInklingMini) score += 800
        if (n.hasVulkan) score += 250
        score += socGenerationBonus(n.socModel)
        score += (n.totalRamMb / 64).coerceIn(0, 600)
        score += (n.availRamMb / 64).coerceIn(0, 400)
        if (n.isCharging) score += 300
        score += (n.batteryPct * 3).coerceIn(0, 300)
        if (!n.isCharging && n.batteryPct < 20) score -= 500
        score -= n.thermal.severity * 450
        return score
    }

    fun brainScore(n: VoltronNodeCapability): Int {
        var score = hostElectionScore(n)
        if (n.hasInklingMini) score += 1200
        score += socGenerationBonus(n.socModel)
        if (n.deviceClass == VoltronDeviceClass.DESKTOP_GPU && n.hasHomeGpu) score += 1500
        // Penalize hot or low-battery mobile devices so brain migrates to cooler/charged sibling
        if (n.deviceClass != VoltronDeviceClass.DESKTOP_GPU) {
            if (n.thermal == VoltronThermalLevel.SEVERE) score -= 2200
            else if (n.thermal == VoltronThermalLevel.MODERATE) score -= 900
            if (!n.isCharging && n.batteryPct <= 15) score -= 1800
        }
        return score
    }

    fun fastVoiceScore(n: VoltronNodeCapability, brainNodeId: String): Int {
        var score = 0
        if (n.hasFastTalker) score += 1000
        if (n.deviceClass == VoltronDeviceClass.PHONE) score += 450
        if (n.deviceClass == VoltronDeviceClass.TABLET) score += 250
        // Prefer offloading 0.8B + Ears/Voice onto a sibling mobile device when multi-device
        if (n.nodeId != brainNodeId && n.deviceClass != VoltronDeviceClass.DESKTOP_GPU) score += 600
        if (n.isCharging) score += 150
        score += (n.batteryPct * 2).coerceIn(0, 200)
        // Lightweight 0.8B CPU voice/triage tolerates light/moderate warmth, but sheds on SEVERE throttling
        score -= if (n.thermal == VoltronThermalLevel.SEVERE) 950 else n.thermal.severity * 150
        return score
    }

    fun mediaArtistScore(n: VoltronNodeCapability, brainNodeId: String): Int {
        var score = 0
        if (n.nodeId != brainNodeId && n.deviceClass != VoltronDeviceClass.DESKTOP_GPU) score += 1400
        if (!n.isSimulatedPeer) score += 450
        if (n.hasImageWorker || (n.hasVulkan && n.totalRamMb >= 6000)) score += 600
        if (n.hasVulkan) score += 500
        score += socGenerationBonus(n.socModel)
        score += (n.totalRamMb / 16).coerceIn(0, 1000)
        score += (n.availRamMb / 32).coerceIn(0, 400)
        if (n.deviceClass == VoltronDeviceClass.PHONE) score += 250
        if (n.isCharging) score += 150
        score -= n.thermal.severity * 350
        return score
    }

    fun mediaBandScore(n: VoltronNodeCapability, usedStudioIds: Set<String>): Int {
        var score = 0
        if (n.nodeId !in usedStudioIds && n.deviceClass != VoltronDeviceClass.DESKTOP_GPU) score += 1600
        if (n.hasMusicWorker) score += 500
        if (n.hasFastTalker) score += 250
        if (n.deviceClass == VoltronDeviceClass.PHONE) score += 350
        if (n.deviceClass == VoltronDeviceClass.TABLET) score += 150
        score += (n.totalRamMb / 32).coerceIn(0, 400)
        if (n.isCharging) score += 120
        score -= n.thermal.severity * 250
        return score
    }

    fun avatarCastScore(n: VoltronNodeCapability, usedMobileIds: Set<String>): Int {
        var score = 0
        if (n.deviceClass == VoltronDeviceClass.TABLET) score += 1100
        else if (n.deviceClass == VoltronDeviceClass.PHONE) score += 700
        else score += 300
        if (n.hasVulkan) score += 300
        // Prefer dedicating an otherwise idle mobile/tablet node to Director Canvas + Avatar + Smart View cast
        if (n.nodeId !in usedMobileIds && n.deviceClass != VoltronDeviceClass.DESKTOP_GPU) score += 650
        if (n.manufacturer.equals("samsung", ignoreCase = true)) score += 120
        score -= n.thermal.severity * 250
        return score
    }

    fun plan(nodes: List<VoltronNodeCapability>, localNodeId: String): VoltronArrayPlan {
        if (nodes.isEmpty()) {
            return VoltronArrayPlan(
                hostNodeId = localNodeId,
                localNodeId = localNodeId,
                nodes = emptyList(),
                assignments = emptyList(),
                topologySummary = "Standalone · 0 nodes",
                studioTier = VoltronStudioTier.SOLO_BRAIN_VOICE,
                realMobileCount = 0,
                simulatedPeerCount = 0,
            )
        }
        val sortedNodes = nodes.distinctBy { it.nodeId }.sortedBy { it.nodeId }
        val host = sortedNodes.maxWith(compareBy<VoltronNodeCapability>({ hostElectionScore(it) }, { it.nodeId }))
        val mobileNodes = sortedNodes.filter { it.deviceClass != VoltronDeviceClass.DESKTOP_GPU }
        val realMobileCount = mobileNodes.count { !it.isSimulatedPeer }
        val simulatedPeerCount = mobileNodes.count { it.isSimulatedPeer }
        val desktopCount = sortedNodes.count { it.deviceClass == VoltronDeviceClass.DESKTOP_GPU }
        val studioTier = VoltronStudioTier.forMobileCount(mobileNodes.size)

        val assignments = mutableListOf<VoltronRoleAssignment>()
        val usedMobileIds = mutableSetOf<String>()
        val usedStudioIds = mutableSetOf<String>()

        // 1. Optional Home GPU Burst node (Desktop/Server RTX GPU)
        val homeGpuNode = sortedNodes
            .filter { it.hasHomeGpu || it.deviceClass == VoltronDeviceClass.DESKTOP_GPU }
            .maxWithOrNull(compareBy<VoltronNodeCapability>({ hostElectionScore(it) }, { it.nodeId }))
        if (homeGpuNode != null) {
            assignments.add(
                VoltronRoleAssignment(
                    role = VoltronRole.HOME_GPU_BURST,
                    nodeId = homeGpuNode.nodeId,
                    nodeDisplayName = homeGpuNode.displayName,
                    reason = "Desktop/LAN GPU burst (generative video/audio/overmind)",
                )
            )
        }

        // 2. Primary Brain (prefer on-device Inkling-2-Mini mobile leader, or desktop if no mobile brain)
        val mobileBrains = sortedNodes.filter { it.deviceClass != VoltronDeviceClass.DESKTOP_GPU && it.hasInklingMini }
        val brainNode = (if (mobileBrains.isNotEmpty()) mobileBrains else sortedNodes)
            .maxWith(compareBy<VoltronNodeCapability>({ brainScore(it) }, { it.nodeId }))
        assignments.add(
            VoltronRoleAssignment(
                role = VoltronRole.BRAIN_PRIMARY,
                nodeId = brainNode.nodeId,
                nodeDisplayName = brainNode.displayName,
                reason = if (brainNode.thermal == VoltronThermalLevel.NOMINAL) {
                    "Best RAM/thermal headroom (${brainNode.totalRamMb / 1024} GB, ${brainNode.batteryPct}%)"
                } else {
                    "Highest available brain score (${brainNode.thermal.label}, ${brainNode.batteryPct}%)"
                },
            )
        )
        if (brainNode.deviceClass != VoltronDeviceClass.DESKTOP_GPU) {
            usedMobileIds.add(brainNode.nodeId)
            usedStudioIds.add(brainNode.nodeId)
        }

        // 3. Dynamic N-phone Local Multimedia Studio roles (#914):
        //    2+ mobile nodes -> unlock Local Artist (Image/Visual Studio) on strongest remaining high-RAM Vulkan node
        if (mobileNodes.size >= 2) {
            val artistNode = mobileNodes.maxWith(
                compareBy<VoltronNodeCapability>({ mediaArtistScore(it, brainNode.nodeId) }, { it.nodeId })
            )
            assignments.add(
                VoltronRoleAssignment(
                    role = VoltronRole.MEDIA_ARTIST,
                    nodeId = artistNode.nodeId,
                    nodeDisplayName = artistNode.displayName,
                    reason = "Dedicated local Artist (Image/Visual worker · ${artistNode.totalRamMb / 1024} GB Vulkan)",
                )
            )
            usedStudioIds.add(artistNode.nodeId)
        }

        //    3+ mobile nodes -> unlock Local Band (Music/Sound Studio) on next distinct mobile peer
        if (mobileNodes.size >= 3) {
            val bandNode = mobileNodes.maxWith(
                compareBy<VoltronNodeCapability>({ mediaBandScore(it, usedStudioIds) }, { it.nodeId })
            )
            assignments.add(
                VoltronRoleAssignment(
                    role = VoltronRole.MEDIA_BAND,
                    nodeId = bandNode.nodeId,
                    nodeDisplayName = bandNode.displayName,
                    reason = if (bandNode.isSimulatedPeer) {
                        "Simulated peer local Band (Music/Sound worker · explicitly labeled)"
                    } else {
                        "Dedicated local Band (Music/Sound worker)"
                    },
                )
            )
            usedStudioIds.add(bandNode.nodeId)
        }

        // 4. Fast Talker + Voice (0.8B + Ears + Plato-Key TTS)
        val fastCandidates = sortedNodes.filter { it.hasFastTalker }.ifEmpty { sortedNodes }
        val fastNode = fastCandidates.maxWith(
            compareBy<VoltronNodeCapability>({ fastVoiceScore(it, brainNode.nodeId) }, { it.nodeId })
        )
        assignments.add(
            VoltronRoleAssignment(
                role = VoltronRole.FAST_TALKER_VOICE,
                nodeId = fastNode.nodeId,
                nodeDisplayName = fastNode.displayName,
                reason = if (fastNode.nodeId != brainNode.nodeId) {
                    "Sharded onto sibling mobile node for zero-contention voice/triage"
                } else {
                    "Co-hosted on primary node (${fastNode.displayName})"
                },
            )
        )
        if (fastNode.deviceClass != VoltronDeviceClass.DESKTOP_GPU) {
            usedMobileIds.add(fastNode.nodeId)
        }

        // 5. Director Canvas + Avatar Renderer + TV Cast (Smart View / Chromecast)
        //    In a 4+ peer studio, prefer the remaining unassigned peer/tablet for Director Canvas!
        val directorUsedIds = if (mobileNodes.size >= 4) usedStudioIds else usedMobileIds
        val avatarNode = sortedNodes.maxWith(
            compareBy<VoltronNodeCapability>({ avatarCastScore(it, directorUsedIds) }, { it.nodeId })
        )
        assignments.add(
            VoltronRoleAssignment(
                role = VoltronRole.AVATAR_TV_CAST,
                nodeId = avatarNode.nodeId,
                nodeDisplayName = avatarNode.displayName,
                reason = if (avatarNode.deviceClass == VoltronDeviceClass.TABLET) {
                    "Tablet OLED dedicated to Director Canvas + Avatar + TV Cast"
                } else if (avatarNode.nodeId !in directorUsedIds) {
                    "Dedicated peer node for Director Canvas + Playtest + TV Cast"
                } else {
                    "Local Director Canvas / Samsung Smart View surface"
                },
            )
        )

        val deviceMix = if (simulatedPeerCount > 0) {
            "$realMobileCount real + $simulatedPeerCount simulated"
        } else {
            "${mobileNodes.size} linked devices"
        }
        val summary = when {
            sortedNodes.size == 1 -> "Solo Node · ${host.displayName} (ready for peers)"
            desktopCount > 0 -> "Voltron Array · $deviceMix + $desktopCount Home GPU · Host: ${host.displayName}"
            else -> "${studioTier.label} · $deviceMix · Host: ${host.displayName}"
        }

        return VoltronArrayPlan(
            hostNodeId = host.nodeId,
            localNodeId = localNodeId,
            nodes = sortedNodes,
            assignments = assignments,
            topologySummary = summary,
            studioTier = studioTier,
            realMobileCount = realMobileCount,
            simulatedPeerCount = simulatedPeerCount,
        )
    }
}

data class VoltronPeerChatResult(
    val ok: Boolean,
    val content: String = "",
    val reasoning: String = "",
    val generatedTokens: Int = 0,
    val tokPerSec: Double = 0.0,
    val ttftMs: Double = 0.0,
    val peerDisplayName: String = "",
    val finishReason: String = "",
    val error: String = "",
)

data class VoltronPeerChatRequest(
    val fromNode: String,
    val thinkingMode: ThinkingMode,
    val maxTokens: Int,
    val messages: List<ChatWireMessage>,
)

typealias VoltronPeerChatHandler = (
    request: VoltronPeerChatRequest,
    onDelta: (reasoning: String, content: String, liveTokS: Double) -> Unit,
) -> NativeGenerateResult

enum class VoltronMediaKind {
    IMAGE,
    MUSIC,
    VOICE,
    DIRECTOR_SCENE;

    companion object {
        fun fromWire(raw: String?): VoltronMediaKind =
            entries.firstOrNull { it.name.equals(raw?.trim(), ignoreCase = true) } ?: IMAGE
    }
}

data class VoltronMediaRequest(
    val jobId: String,
    val fromNode: String,
    val kind: VoltronMediaKind,
    val prompt: String,
    val conditioningB64: String = "",
    val width: Int = 128,
    val height: Int = 128,
    val durationMs: Int = 1200,
    val seed: Int = 42,
) {
    fun toJson(): String = buildString(512) {
        append("{\"jobId\":"); MiniJson.appendString(this, jobId)
        append(",\"fromNode\":"); MiniJson.appendString(this, fromNode)
        append(",\"kind\":"); MiniJson.appendString(this, kind.name)
        append(",\"prompt\":"); MiniJson.appendString(this, prompt)
        append(",\"conditioningB64\":"); MiniJson.appendString(this, conditioningB64)
        append(",\"width\":").append(width)
        append(",\"height\":").append(height)
        append(",\"durationMs\":").append(durationMs)
        append(",\"seed\":").append(seed)
        append('}')
    }

    companion object {
        const val MAX_CONDITIONING_BYTES = 2 * 1024 * 1024 // 2 MiB Plato-Key budget

        fun fromJson(raw: String): VoltronMediaRequest? = runCatching {
            val obj = MiniJson.parseObject(raw)
            val jobId = (obj["jobId"] as? String).orEmpty().ifBlank { "job-${System.currentTimeMillis()}" }
            val fromNode = (obj["fromNode"] as? String).orEmpty().ifBlank { "Voltron peer" }
            val kind = VoltronMediaKind.fromWire(obj["kind"] as? String)
            val prompt = (obj["prompt"] as? String).orEmpty()
            val conditioningB64 = (obj["conditioningB64"] as? String).orEmpty()
            val width = ((obj["width"] as? Number)?.toInt() ?: 128).coerceIn(16, 768)
            val height = ((obj["height"] as? Number)?.toInt() ?: 128).coerceIn(16, 768)
            val durationMs = ((obj["durationMs"] as? Number)?.toInt() ?: 1200).coerceIn(250, 5000)
            val seed = (obj["seed"] as? Number)?.toInt() ?: 42
            VoltronMediaRequest(
                jobId = jobId,
                fromNode = fromNode,
                kind = kind,
                prompt = prompt,
                conditioningB64 = conditioningB64,
                width = width,
                height = height,
                durationMs = durationMs,
                seed = seed,
            )
        }.getOrNull()
    }
}

data class VoltronMediaResult(
    val ok: Boolean,
    val jobId: String = "",
    val kind: VoltronMediaKind = VoltronMediaKind.IMAGE,
    val peerNodeId: String = "",
    val peerDisplayName: String = "",
    val isSimulatedPeer: Boolean = false,
    val workerMode: String = "",
    val conditioningBytes: Int = 0,
    val conditioningSha256: String = "",
    val artifactMime: String = "",
    val artifactBytes: Int = 0,
    val artifactSha256: String = "",
    val artifactB64: String = "",
    val elapsedMs: Double = 0.0,
    val error: String = "",
) {
    fun toJson(): String = buildString(512) {
        append("{\"ok\":").append(ok)
        append(",\"jobId\":"); MiniJson.appendString(this, jobId)
        append(",\"kind\":"); MiniJson.appendString(this, kind.name)
        append(",\"peerNodeId\":"); MiniJson.appendString(this, peerNodeId)
        append(",\"peerDisplayName\":"); MiniJson.appendString(this, peerDisplayName)
        append(",\"isSimulatedPeer\":").append(isSimulatedPeer)
        append(",\"workerMode\":"); MiniJson.appendString(this, workerMode)
        append(",\"conditioningBytes\":").append(conditioningBytes)
        append(",\"conditioningSha256\":"); MiniJson.appendString(this, conditioningSha256)
        append(",\"artifactMime\":"); MiniJson.appendString(this, artifactMime)
        append(",\"artifactBytes\":").append(artifactBytes)
        append(",\"artifactSha256\":"); MiniJson.appendString(this, artifactSha256)
        append(",\"artifactB64\":"); MiniJson.appendString(this, artifactB64)
        append(",\"elapsedMs\":").append(String.format(java.util.Locale.US, "%.2f", elapsedMs))
        append(",\"error\":"); MiniJson.appendString(this, error)
        append('}')
    }

    companion object {
        fun fromJson(raw: String): VoltronMediaResult? = runCatching {
            val obj = MiniJson.parseObject(raw)
            VoltronMediaResult(
                ok = (obj["ok"] as? Boolean) ?: false,
                jobId = (obj["jobId"] as? String).orEmpty(),
                kind = VoltronMediaKind.fromWire(obj["kind"] as? String),
                peerNodeId = (obj["peerNodeId"] as? String).orEmpty(),
                peerDisplayName = (obj["peerDisplayName"] as? String).orEmpty(),
                isSimulatedPeer = (obj["isSimulatedPeer"] as? Boolean) ?: false,
                workerMode = (obj["workerMode"] as? String).orEmpty(),
                conditioningBytes = (obj["conditioningBytes"] as? Number)?.toInt() ?: 0,
                conditioningSha256 = (obj["conditioningSha256"] as? String).orEmpty(),
                artifactMime = (obj["artifactMime"] as? String).orEmpty(),
                artifactBytes = (obj["artifactBytes"] as? Number)?.toInt() ?: 0,
                artifactSha256 = (obj["artifactSha256"] as? String).orEmpty(),
                artifactB64 = (obj["artifactB64"] as? String).orEmpty(),
                elapsedMs = (obj["elapsedMs"] as? Number)?.toDouble() ?: 0.0,
                error = (obj["error"] as? String).orEmpty(),
            )
        }.getOrNull()
    }
}

/**
 * Deterministic local media & Plato-Key conditioning worker for #914 Voltron LAN handoff.
 * Enforces the <=2 MiB Plato-Key conditioning budget, verifies SHA-256 over the received tensor bytes,
 * and synthesizes real spec-compliant PNG / 16-bit PCM WAV / Director Scene artifacts locally
 * (honestly labeled as procedural/synth v1 until quantized DiT / YuE2-3B / TTS weights are loaded).
 */
object VoltronLocalMediaWorker {
    fun sha256Hex(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    fun execute(
        req: VoltronMediaRequest,
        localNodeId: String,
        localDisplayName: String,
        isSimulatedPeer: Boolean = false,
    ): VoltronMediaResult {
        val t0 = System.nanoTime()
        val condBytes = try {
            if (req.conditioningB64.isBlank()) ByteArray(0) else Base64.getDecoder().decode(req.conditioningB64)
        } catch (_: Exception) {
            return VoltronMediaResult(
                ok = false,
                jobId = req.jobId,
                kind = req.kind,
                peerNodeId = localNodeId,
                peerDisplayName = localDisplayName,
                isSimulatedPeer = isSimulatedPeer,
                error = "invalid_conditioning_b64",
            )
        }
        if (condBytes.size > VoltronMediaRequest.MAX_CONDITIONING_BYTES) {
            return VoltronMediaResult(
                ok = false,
                jobId = req.jobId,
                kind = req.kind,
                peerNodeId = localNodeId,
                peerDisplayName = localDisplayName,
                isSimulatedPeer = isSimulatedPeer,
                conditioningBytes = condBytes.size,
                error = "conditioning_exceeds_2mb_limit",
            )
        }
        val condSha = sha256Hex(condBytes)
        val seedInput = "${req.jobId}|${req.kind.name}|${req.prompt}|${req.seed}|$condSha".toByteArray(Charsets.UTF_8)
        val (artBytes, mime, mode) = when (req.kind) {
            VoltronMediaKind.IMAGE -> Triple(
                synthesizePng(req.width.coerceIn(16, 256), req.height.coerceIn(16, 256), seedInput),
                "image/png",
                "local_procedural_png_v1",
            )
            VoltronMediaKind.MUSIC, VoltronMediaKind.VOICE -> Triple(
                synthesizeWav(req.durationMs.coerceIn(250, 5000), seedInput),
                "audio/wav",
                "local_pcm_synth_wav_v1",
            )
            VoltronMediaKind.DIRECTOR_SCENE -> {
                val sceneJson = buildString(256) {
                    append("{\"jobId\":"); MiniJson.appendString(this, req.jobId)
                    append(",\"directorNode\":"); MiniJson.appendString(this, localNodeId)
                    append(",\"directorDisplayName\":"); MiniJson.appendString(this, localDisplayName)
                    append(",\"prompt\":"); MiniJson.appendString(this, req.prompt)
                    append(",\"conditioningSha256\":"); MiniJson.appendString(this, condSha)
                    append(",\"conditioningBytes\":").append(condBytes.size)
                    append(",\"seed\":").append(req.seed)
                    append('}')
                }.toByteArray(Charsets.UTF_8)
                Triple(sceneJson, "application/json", "local_director_scene_v1")
            }
        }
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        return VoltronMediaResult(
            ok = true,
            jobId = req.jobId,
            kind = req.kind,
            peerNodeId = localNodeId,
            peerDisplayName = localDisplayName,
            isSimulatedPeer = isSimulatedPeer,
            workerMode = mode,
            conditioningBytes = condBytes.size,
            conditioningSha256 = condSha,
            artifactMime = mime,
            artifactBytes = artBytes.size,
            artifactSha256 = sha256Hex(artBytes),
            artifactB64 = Base64.getEncoder().encodeToString(artBytes),
            elapsedMs = elapsedMs,
        )
    }

    private fun synthesizePng(width: Int, height: Int, seedBytes: ByteArray): ByteArray {
        val h = MessageDigest.getInstance("SHA-256").digest(seedBytes)
        val r0 = h[0].toInt() and 0xff
        val g0 = h[1].toInt() and 0xff
        val b0 = h[2].toInt() and 0xff
        val r1 = h[3].toInt() and 0xff
        val g1 = h[4].toInt() and 0xff
        val b1 = h[5].toInt() and 0xff
        val phase = ((h[6].toInt() and 0xff) / 255.0) * 2.0 * PI
        val raw = ByteArray(height * (1 + width * 3))
        var pos = 0
        for (y in 0 until height) {
            raw[pos++] = 0
            val fy = y.toDouble() / (height - 1).coerceAtLeast(1)
            for (x in 0 until width) {
                val fx = x.toDouble() / (width - 1).coerceAtLeast(1)
                val wave = (28.0 * sin((fx * 6.0 + fy * 4.0) * PI + phase)).roundToInt()
                raw[pos++] = ((r0 * (1.0 - fx) + r1 * fx).roundToInt() + wave).coerceIn(0, 255).toByte()
                raw[pos++] = ((g0 * (1.0 - fy) + g1 * fy).roundToInt() + wave).coerceIn(0, 255).toByte()
                raw[pos++] = (((b0 + b1) / 2) - wave).coerceIn(0, 255).toByte()
            }
        }
        val deflater = Deflater(Deflater.DEFAULT_COMPRESSION)
        deflater.setInput(raw)
        deflater.finish()
        val idatOut = ByteArrayOutputStream()
        val tmp = ByteArray(4096)
        while (!deflater.finished()) {
            val n = deflater.deflate(tmp)
            if (n > 0) idatOut.write(tmp, 0, n)
        }
        deflater.end()

        val ihdr = ByteArrayOutputStream(13).apply {
            writeBe32(this, width)
            writeBe32(this, height)
            write(8) // bit depth
            write(2) // RGB
            write(0) // compression
            write(0) // filter
            write(0) // interlace
        }.toByteArray()

        val out = ByteArrayOutputStream()
        out.write(byteArrayOf(0x89.toByte(), 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A))
        writePngChunk(out, "IHDR", ihdr)
        writePngChunk(out, "IDAT", idatOut.toByteArray())
        writePngChunk(out, "IEND", ByteArray(0))
        return out.toByteArray()
    }

    private fun writeBe32(out: ByteArrayOutputStream, v: Int) {
        out.write((v ushr 24) and 0xff)
        out.write((v ushr 16) and 0xff)
        out.write((v ushr 8) and 0xff)
        out.write(v and 0xff)
    }

    private fun writePngChunk(out: ByteArrayOutputStream, tag: String, data: ByteArray) {
        val tagBytes = tag.toByteArray(Charsets.US_ASCII)
        writeBe32(out, data.size)
        out.write(tagBytes)
        out.write(data)
        val crc = CRC32()
        crc.update(tagBytes)
        crc.update(data)
        writeBe32(out, crc.value.toInt())
    }

    private fun synthesizeWav(durationMs: Int, seedBytes: ByteArray): ByteArray {
        val sampleRate = 22050
        val numSamples = (sampleRate * durationMs) / 1000
        val h = MessageDigest.getInstance("SHA-256").digest(seedBytes)
        val rootHz = 220.0 * Math.pow(2.0, ((h[0].toInt() and 0xff) % 12) / 12.0)
        val chord = doubleArrayOf(rootHz, rootHz * 1.25, rootHz * 1.5, rootHz * 2.0)
        val dataSize = numSamples * 2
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
        val seg = (numSamples / 4).coerceAtLeast(1)
        for (i in 0 until numSamples) {
            val t = i.toDouble() / sampleRate
            val env = minOf(1.0, t / 0.04) * minOf(1.0, (numSamples - i) / (sampleRate * 0.08))
            val note = chord[(i / seg) % chord.size]
            val v = 0.25 * sin(2.0 * PI * rootHz * t) + 0.20 * sin(2.0 * PI * note * t)
            val s = (v * env * 32767.0).roundToInt().coerceIn(-32767, 32767)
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

/**
 * Wire protocol helpers for local-LAN Voltron peer-to-peer streaming chat (`/v1/voltron/chat`).
 */
object VoltronWireProtocol {
    fun isLocalLanIpOrLoopback(host: String): Boolean {
        val h = host.trim().lowercase()
        if (h == "127.0.0.1" || h == "localhost") return true
        val parts = h.split('.')
        if (parts.size != 4) return false
        val nums = parts.map { it.toIntOrNull() ?: return false }
        if (nums.any { it !in 0..255 }) return false
        return when {
            nums[0] == 10 -> true
            nums[0] == 192 && nums[1] == 168 -> true
            nums[0] == 172 && nums[1] in 16..31 -> true
            else -> false
        }
    }

    fun encodeChatRequest(
        fromNode: String,
        thinkingMode: ThinkingMode,
        maxTokens: Int,
        messages: List<ChatWireMessage>,
    ): String = buildString(512) {
        append("{\"fromNode\":"); MiniJson.appendString(this, fromNode)
        append(",\"thinkingMode\":"); MiniJson.appendString(this, thinkingMode.name)
        append(",\"maxTokens\":").append(maxTokens)
        append(",\"messages\":").append(MiniJson.encodeChatMessagesJson(messages))
        append('}')
    }

    @Suppress("UNCHECKED_CAST")
    fun parseChatRequest(raw: String): VoltronPeerChatRequest? = runCatching {
        val obj = MiniJson.parseObject(raw)
        val fromNode = (obj["fromNode"] as? String).orEmpty().ifBlank { "Voltron peer" }
        val thinking = ThinkingMode.fromName(obj["thinkingMode"] as? String)
        val maxTok = ((obj["maxTokens"] as? Number)?.toInt() ?: 512).coerceIn(32, 2048)
        val rawMsgs = (obj["messages"] as? List<*>) ?: return null
        val msgs = rawMsgs.mapNotNull { entry ->
            val m = entry as? Map<String, Any?> ?: return@mapNotNull null
            val role = (m["role"] as? String)?.trim().orEmpty()
            val content = (m["content"] as? String).orEmpty()
            if (role.isEmpty()) return@mapNotNull null
            ChatWireMessage(role = role, content = content)
        }
        if (msgs.isEmpty()) return null
        VoltronPeerChatRequest(fromNode = fromNode, thinkingMode = thinking, maxTokens = maxTok, messages = msgs)
    }.getOrNull()

    fun encodeSseDelta(reasoning: String, content: String, liveTokS: Double): String = buildString {
        append("data: {\"r\":"); MiniJson.appendString(this, reasoning)
        append(",\"c\":"); MiniJson.appendString(this, content)
        append(",\"tps\":").append(String.format(java.util.Locale.US, "%.2f", liveTokS))
        append("}\n\n")
    }

    fun encodeSseDone(
        generatedTokens: Int,
        tokPerSec: Double,
        peerDisplayName: String,
        finishReason: String,
        error: String = "",
    ): String = buildString {
        append("data: {\"done\":true,\"tokens\":").append(generatedTokens)
        append(",\"tps\":").append(String.format(java.util.Locale.US, "%.2f", tokPerSec))
        append(",\"peer\":"); MiniJson.appendString(this, peerDisplayName)
        append(",\"finish\":"); MiniJson.appendString(this, finishReason)
        append(",\"error\":"); MiniJson.appendString(this, error)
        append("}\n\n")
    }
}

/**
 * Local-LAN peer discovery & capability service for the Voltron Quantum-Linked Array (#914 / #872).
 * Uses Android NsdManager (`_atlas-voltron._tcp.`) + a lightweight local HTTP JSON capability
 * and streaming peer-chat server (`/v1/voltron/capability`, `/v1/voltron/chat`).
 * Strictly opt-in local Wi-Fi only; zero cloud servers.
 */
class VoltronMeshService(private val appContext: Context) {
    companion object {
        private const val TAG = "VoltronArray"
        const val SERVICE_TYPE = "_atlas-voltron._tcp."
        const val DISCOVERY_UDP_PORT = 41914
    }

    val localNodeId: String = buildStableNodeId()
    private val peers = ConcurrentHashMap<String, VoltronNodeCapability>()
    private val running = AtomicBoolean(false)
    private val ioExec = Executors.newCachedThreadPool()
    private val kokoroVoiceWorker by lazy {
        KokoroNeuralTtsWorker(java.io.File(appContext.filesDir, "models/kokoro-82m-onnx"))
    }
    private val sdImageWorker by lazy {
        SdNeuralImageWorker(java.io.File(appContext.filesDir, "models/sdxs-512-gguf"))
    }

    @Volatile private var hasFastTalker: Boolean = false
    @Volatile private var hasInklingMini: Boolean = false
    @Volatile private var hasVulkan: Boolean = true
    @Volatile private var homeBrainPeer: VoltronNodeCapability? = null
    @Volatile private var peerChatHandler: VoltronPeerChatHandler? = null
    @Volatile private var serverSocket: ServerSocket? = null
    @Volatile private var udpSocket: DatagramSocket? = null
    @Volatile private var multicastLock: WifiManager.MulticastLock? = null
    @Volatile private var wifiLock: WifiManager.WifiLock? = null
    @Volatile private var registeredServiceName: String? = null
    @Volatile private var nsdManager: NsdManager? = null
    @Volatile private var regListener: NsdManager.RegistrationListener? = null
    @Volatile private var discListener: NsdManager.DiscoveryListener? = null

    private val _isMeshEnabled = MutableStateFlow(false)
    val isMeshEnabled: StateFlow<Boolean> = _isMeshEnabled.asStateFlow()

    private val _servingPeerLabel = MutableStateFlow("")
    val servingPeerLabel: StateFlow<String> = _servingPeerLabel.asStateFlow()

    private val _arrayPlan = MutableStateFlow(recomputePlanInternal())
    val arrayPlan: StateFlow<VoltronArrayPlan> = _arrayPlan.asStateFlow()

    fun setPeerChatHandler(handler: VoltronPeerChatHandler?) {
        peerChatHandler = handler
    }

    private fun buildStableNodeId(): String {
        val raw = "${Build.MANUFACTURER}:${Build.MODEL}:${Build.DEVICE}:${Build.HARDWARE}:${appContext.packageName}"
        val digest = MessageDigest.getInstance("SHA-256").digest(raw.toByteArray(Charsets.UTF_8))
        val shortHex = digest.take(4).joinToString("") { "%02x".format(it) }
        val cleanModel = Build.MODEL.replace(Regex("[^A-Za-z0-9]"), "").lowercase().take(12).ifBlank { "android" }
        return "$cleanModel-$shortHex"
    }

    fun updateLocalTierState(
        fastTalkerReady: Boolean,
        inklingMiniReady: Boolean,
        vulkanReady: Boolean = true,
    ) {
        hasFastTalker = fastTalkerReady
        hasInklingMini = inklingMiniReady
        hasVulkan = vulkanReady
        refreshPlan()
        if (running.get()) {
            ioExec.execute {
                runCatching {
                    val payload = snapshotLocalCapability().toJson().toByteArray(Charsets.UTF_8)
                    DatagramSocket().use { ds ->
                        ds.broadcast = true
                        for (addr in findBroadcastAddresses()) {
                            ds.send(DatagramPacket(payload, payload.size, addr, DISCOVERY_UDP_PORT))
                        }
                    }
                }
            }
        }
    }

    fun updateHomeBrainPeer(reachable: Boolean, baseUrl: String, modelId: String) {
        homeBrainPeer = if (reachable && baseUrl.isNotBlank()) {
            val cleanHost = baseUrl.removePrefix("http://").removePrefix("https://").substringBefore("/")
            val hostOnly = cleanHost.substringBefore(":")
            val portNum = cleanHost.substringAfter(":", "8080").toIntOrNull() ?: 8080
            VoltronNodeCapability(
                nodeId = "homegpu-${hostOnly.replace('.', '-')}",
                displayName = if (modelId.isNotBlank()) "Home GPU ($modelId)" else "Home GPU ($hostOnly)",
                manufacturer = "Atlas LAN",
                model = modelId.ifBlank { "ingine-serve" },
                socModel = "Home GPU Server",
                deviceClass = VoltronDeviceClass.DESKTOP_GPU,
                totalRamMb = 65536,
                availRamMb = 49152,
                batteryPct = 100,
                isCharging = true,
                thermal = VoltronThermalLevel.NOMINAL,
                hasVulkan = true,
                hasFastTalker = true,
                hasInklingMini = true,
                hasHomeGpu = true,
                hostAddress = hostOnly,
                port = portNum,
                lastSeenMs = System.currentTimeMillis(),
            )
        } else {
            null
        }
        refreshPlan()
    }

    fun snapshotLocalCapability(): VoltronNodeCapability {
        val am = appContext.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
        val mi = ActivityManager.MemoryInfo()
        val (totalMb, availMb) = if (am != null) {
            am.getMemoryInfo(mi)
            (mi.totalMem / (1024L * 1024L)).toInt() to (mi.availMem / (1024L * 1024L)).toInt()
        } else {
            0 to 0
        }

        val batIntent = runCatching {
            appContext.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
        }.getOrNull()
        val level = batIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = batIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, 100) ?: 100
        val batPct = if (level >= 0 && scale > 0) ((level * 100) / scale).coerceIn(0, 100) else 100
        val status = batIntent?.getIntExtra(BatteryManager.EXTRA_STATUS, -1) ?: -1
        val charging = status == BatteryManager.BATTERY_STATUS_CHARGING || status == BatteryManager.BATTERY_STATUS_FULL

        val pm = appContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
        val thermal = if (pm != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            VoltronThermalLevel.fromAndroidThermalStatus(pm.currentThermalStatus)
        } else {
            VoltronThermalLevel.NOMINAL
        }

        val swDp = appContext.resources.configuration.smallestScreenWidthDp
        val deviceClass = if (swDp >= 600) VoltronDeviceClass.TABLET else VoltronDeviceClass.PHONE
        val soc = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) Build.SOC_MODEL.orEmpty() else Build.HARDWARE.orEmpty()
        val display = VoltronDeviceNames.friendlyName(Build.MODEL.orEmpty(), Build.MANUFACTURER.orEmpty())

        return VoltronNodeCapability(
            nodeId = localNodeId,
            displayName = display,
            manufacturer = Build.MANUFACTURER.orEmpty(),
            model = Build.MODEL.orEmpty(),
            socModel = soc,
            deviceClass = deviceClass,
            totalRamMb = totalMb,
            availRamMb = availMb,
            batteryPct = batPct,
            isCharging = charging,
            thermal = thermal,
            hasVulkan = hasVulkan,
            hasFastTalker = hasFastTalker,
            hasInklingMini = hasInklingMini,
            hasHomeGpu = false,
            hasImageWorker = hasVulkan && totalMb >= 6000,
            hasMusicWorker = totalMb >= 4000,
            isSimulatedPeer = false,
            hostAddress = findLocalLanIpv4().orEmpty(),
            port = serverSocket?.localPort ?: 0,
            lastSeenMs = System.currentTimeMillis(),
        )
    }

    fun refreshPlan(): VoltronArrayPlan {
        val plan = recomputePlanInternal()
        _arrayPlan.value = plan
        return plan
    }

    private fun recomputePlanInternal(): VoltronArrayPlan {
        val now = System.currentTimeMillis()
        // Drop stale mDNS peers unseen for >180s
        peers.entries.removeIf { (_, cap) -> now - cap.lastSeenMs > 180_000L }
        val all = mutableListOf(snapshotLocalCapability())
        homeBrainPeer?.let { all.add(it) }
        all.addAll(peers.values)
        return VoltronRolePlanner.plan(all, localNodeId)
    }

    fun startMesh() {
        if (!running.compareAndSet(false, true)) return
        _isMeshEnabled.value = true
        // Keep Android 15/16/17 cached-app freezer from suspending our Voltron peer server when screen locks
        runCatching {
            InklingInferenceService.updateStatus(appContext, "Voltron Mesh active · serving local LAN peers")
        }
        runCatching {
            val wm = appContext.applicationContext.getSystemService(Context.WIFI_SERVICE) as? WifiManager
            val lock = wm?.createMulticastLock("atlas-voltron-mesh")
            lock?.setReferenceCounted(false)
            lock?.acquire()
            multicastLock = lock
            @Suppress("DEPRECATION")
            val wMode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                WifiManager.WIFI_MODE_FULL_LOW_LATENCY
            } else {
                WifiManager.WIFI_MODE_FULL_HIGH_PERF
            }
            val wLock = wm?.createWifiLock(wMode, "atlas-voltron-wifi")
            wLock?.setReferenceCounted(false)
            wLock?.acquire()
            wifiLock = wLock
        }
        ioExec.execute {
            runCatching {
                val sock = ServerSocket(0)
                serverSocket = sock
                val localPort = sock.localPort
                Log.i(TAG, "voltron_cap_server_started node=$localNodeId port=$localPort ip=${findLocalLanIpv4()}")
                refreshPlan()
                registerAndDiscoverNsd(localPort)
                startUdpBeaconLoop()
                while (running.get() && !sock.isClosed) {
                    val client = runCatching { sock.accept() }.getOrNull() ?: break
                    ioExec.execute { handleCapabilityRequest(client) }
                }
            }.onFailure { ex ->
                Log.w(TAG, "voltron_mesh_start_error err=${ex.message}")
            }
        }
    }

    fun stopMesh() {
        if (!running.compareAndSet(true, false)) return
        _isMeshEnabled.value = false
        runCatching { serverSocket?.close() }
        serverSocket = null
        runCatching { udpSocket?.close() }
        udpSocket = null
        runCatching { multicastLock?.release() }
        multicastLock = null
        runCatching { wifiLock?.release() }
        wifiLock = null
        runCatching { InklingInferenceService.stop(appContext) }
        val mgr = nsdManager
        regListener?.let { l -> runCatching { mgr?.unregisterService(l) } }
        discListener?.let { l -> runCatching { mgr?.stopServiceDiscovery(l) } }
        regListener = null
        discListener = null
        registeredServiceName = null
        peers.clear()
        refreshPlan()
        Log.i(TAG, "voltron_mesh_stopped node=$localNodeId")
    }

    private fun startUdpBeaconLoop() {
        // Receiver thread on UDP 41914 (instant peer discovery even when home routers filter mDNS 5353)
        ioExec.execute {
            runCatching {
                val ds = DatagramSocket(null).apply {
                    reuseAddress = true
                    broadcast = true
                    soTimeout = 1500
                    bind(InetSocketAddress(DISCOVERY_UDP_PORT))
                }
                udpSocket = ds
                Log.i(TAG, "voltron_udp_beacon_listening port=$DISCOVERY_UDP_PORT")
                val buf = ByteArray(2048)
                while (running.get() && !ds.isClosed) {
                    val pkt = DatagramPacket(buf, buf.size)
                    val got = runCatching { ds.receive(pkt); true }.getOrDefault(false)
                    if (!got) continue
                    val raw = String(pkt.data, pkt.offset, pkt.length, Charsets.UTF_8)
                    val cap = VoltronNodeCapability.fromJson(raw) ?: continue
                    if (cap.nodeId == localNodeId) continue
                    val senderIp = pkt.address?.hostAddress?.takeIf { VoltronWireProtocol.isLocalLanIpOrLoopback(it) }
                        ?: cap.hostAddress.takeIf { VoltronWireProtocol.isLocalLanIpOrLoopback(it) }
                        ?: continue
                    if (cap.port <= 0) continue
                    val isNew = !peers.containsKey(cap.nodeId)
                    peers[cap.nodeId] = cap.copy(hostAddress = senderIp, lastSeenMs = System.currentTimeMillis())
                    if (isNew) {
                        Log.i(TAG, "voltron_peer_joined via=udp_beacon node=${cap.nodeId} model=${cap.displayName} ip=$senderIp:${cap.port} ramMb=${cap.totalRamMb} inkling=${cap.hasInklingMini}")
                    }
                    refreshPlan()
                }
            }.onFailure { ex ->
                Log.w(TAG, "voltron_udp_rx_error err=${ex.message}")
            }
        }
        // Broadcaster thread: announces local live capability every 2.5s to subnet broadcast + 255.255.255.255
        ioExec.execute {
            val sendSock = runCatching { DatagramSocket().apply { broadcast = true } }.getOrNull() ?: return@execute
            try {
                while (running.get()) {
                    runCatching {
                        val payload = snapshotLocalCapability().toJson().toByteArray(Charsets.UTF_8)
                        val targets = findBroadcastAddresses()
                        for (addr in targets) {
                            sendSock.send(DatagramPacket(payload, payload.size, addr, DISCOVERY_UDP_PORT))
                        }
                    }
                    Thread.sleep(2500L)
                }
            } catch (_: InterruptedException) {
            } finally {
                runCatching { sendSock.close() }
            }
        }
    }

    private fun findBroadcastAddresses(): List<InetAddress> {
        val out = LinkedHashSet<InetAddress>()
        runCatching {
            val ifaces = NetworkInterface.getNetworkInterfaces() ?: return@runCatching
            while (ifaces.hasMoreElements()) {
                val ni = ifaces.nextElement()
                if (!ni.isUp || ni.isLoopback) continue
                for (ia in ni.interfaceAddresses) {
                    val b = ia.broadcast
                    if (b is Inet4Address) out.add(b)
                }
            }
        }
        runCatching { out.add(InetAddress.getByName("255.255.255.255")) }
        return out.toList()
    }

    fun openSmartViewOrCastSettings(): Boolean {
        val intents = listOf(
            Intent("com.samsung.wfd.LAUNCH_WFD_PICKER_DLG").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
            Intent(Settings.ACTION_CAST_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
        )
        for (intent in intents) {
            val ok = runCatching {
                appContext.startActivity(intent)
                true
            }.getOrDefault(false)
            if (ok) return true
        }
        return false
    }

    private fun handleCapabilityRequest(client: Socket) {
        runCatching {
            client.use { sock ->
                sock.soTimeout = 180_000
                val reader = BufferedReader(InputStreamReader(sock.getInputStream(), Charsets.UTF_8))
                val reqLine = reader.readLine() ?: return
                var contentLength = 0
                while (true) {
                    val h = reader.readLine() ?: break
                    if (h.isEmpty()) break
                    if (h.startsWith("Content-Length:", ignoreCase = true)) {
                        contentLength = h.substringAfter(':').trim().toIntOrNull() ?: 0
                    }
                }
                val out: OutputStream = sock.getOutputStream()
                if (reqLine.startsWith("POST ") && reqLine.contains("/v1/voltron/chat")) {
                    val bodyBuf = CharArray(contentLength.coerceIn(0, 262_144))
                    var read = 0
                    while (read < bodyBuf.size) {
                        val n = reader.read(bodyBuf, read, bodyBuf.size - read)
                        if (n <= 0) break
                        read += n
                    }
                    val req = VoltronWireProtocol.parseChatRequest(String(bodyBuf, 0, read))
                    val handler = peerChatHandler
                    if (req == null || handler == null || !hasInklingMini) {
                        val errBody = """{"error":"peer_brain_unavailable"}""".toByteArray(Charsets.UTF_8)
                        val hdr = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: ${errBody.size}\r\nConnection: close\r\n\r\n"
                        out.write(hdr.toByteArray(Charsets.US_ASCII))
                        out.write(errBody)
                        out.flush()
                        return
                    }
                    val localName = snapshotLocalCapability().displayName
                    Log.i(TAG, "voltron_peer_chat_start from=\"${req.fromNode}\" mode=${req.thinkingMode} msgs=${req.messages.size}")
                    _servingPeerLabel.value = "Serving Voltron peer: ${req.fromNode}"
                    try {
                        val hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                        out.write(hdr.toByteArray(Charsets.US_ASCII))
                        out.flush()
                        val genRes = handler(req) { rDelta, cDelta, liveTps ->
                            if (rDelta.isNotEmpty() || cDelta.isNotEmpty()) {
                                runCatching {
                                    out.write(VoltronWireProtocol.encodeSseDelta(rDelta, cDelta, liveTps).toByteArray(Charsets.UTF_8))
                                    out.flush()
                                }
                            }
                        }
                        runCatching {
                            out.write(
                                VoltronWireProtocol.encodeSseDone(
                                    generatedTokens = genRes.generatedTokens,
                                    tokPerSec = genRes.decodeTokPerSec,
                                    peerDisplayName = localName,
                                    finishReason = genRes.finishReason,
                                    error = genRes.error,
                                ).toByteArray(Charsets.UTF_8)
                            )
                            out.flush()
                        }
                        Log.i(TAG, "voltron_peer_chat_done from=\"${req.fromNode}\" tok=${genRes.generatedTokens} tok_s=${"%.1f".format(genRes.decodeTokPerSec)} finish=${genRes.finishReason}")
                    } finally {
                        _servingPeerLabel.value = ""
                    }
                    return
                }

                if (reqLine.startsWith("POST ") && reqLine.contains("/v1/voltron/media")) {
                    val maxBodyBytes = 4 * 1024 * 1024
                    if (contentLength > maxBodyBytes) {
                        val errBody = """{"ok":false,"error":"payload_too_large"}""".toByteArray(Charsets.UTF_8)
                        val hdr = "HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json\r\nContent-Length: ${errBody.size}\r\nConnection: close\r\n\r\n"
                        out.write(hdr.toByteArray(Charsets.US_ASCII))
                        out.write(errBody)
                        out.flush()
                        return
                    }
                    val bodyBuf = CharArray(contentLength.coerceIn(0, maxBodyBytes))
                    var read = 0
                    while (read < bodyBuf.size) {
                        val n = reader.read(bodyBuf, read, bodyBuf.size - read)
                        if (n <= 0) break
                        read += n
                    }
                    val mReq = VoltronMediaRequest.fromJson(String(bodyBuf, 0, read))
                    val localCap = snapshotLocalCapability()
                    if (mReq == null) {
                        val errBody = """{"ok":false,"error":"invalid_media_request"}""".toByteArray(Charsets.UTF_8)
                        val hdr = "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: ${errBody.size}\r\nConnection: close\r\n\r\n"
                        out.write(hdr.toByteArray(Charsets.US_ASCII))
                        out.write(errBody)
                        out.flush()
                        return
                    }
                    _servingPeerLabel.value = "Media ${mReq.kind.name}: ${mReq.fromNode}"
                    val res = try {
                        executeLocalOrNeuralMediaJob(mReq, localCap.displayName)
                    } finally {
                        _servingPeerLabel.value = ""
                    }
                    Log.i(TAG, "voltron_peer_media_done job=${res.jobId} kind=${res.kind} from=\"${mReq.fromNode}\" ok=${res.ok} condBytes=${res.conditioningBytes} artBytes=${res.artifactBytes} ms=${"%.1f".format(res.elapsedMs)}")
                    val payload = res.toJson().toByteArray(Charsets.UTF_8)
                    val code = if (res.ok) "200 OK" else if (res.error.contains("2mb")) "413 Payload Too Large" else "400 Bad Request"
                    val hdr = "HTTP/1.1 $code\r\nContent-Type: application/json\r\nContent-Length: ${payload.size}\r\nConnection: close\r\n\r\n"
                    out.write(hdr.toByteArray(Charsets.US_ASCII))
                    out.write(payload)
                    out.flush()
                    return
                }

                val isPlan = reqLine.contains("/v1/voltron/plan")
                val isCap = reqLine.contains("/v1/voltron/capability") || reqLine.contains("GET / ")
                val body = when {
                    isPlan -> refreshPlan().toJson()
                    isCap -> snapshotLocalCapability().toJson()
                    else -> """{"error":"not_found"}"""
                }
                val status = if (isPlan || isCap) "200 OK" else "404 Not Found"
                val payload = body.toByteArray(Charsets.UTF_8)
                val resp = "HTTP/1.1 $status\r\nContent-Type: application/json\r\nContent-Length: ${payload.size}\r\nConnection: close\r\n\r\n"
                out.write(resp.toByteArray(Charsets.US_ASCII))
                out.write(payload)
                out.flush()
            }
        }.onFailure { ex ->
            Log.w(TAG, "voltron_peer_socket_error err=${ex.javaClass.simpleName}: ${ex.message}")
        }
    }

    private fun executeLocalOrNeuralMediaJob(req: VoltronMediaRequest, localDisplayName: String): VoltronMediaResult {
        val t0 = System.nanoTime()
        val condBytes = try {
            if (req.conditioningB64.isBlank()) ByteArray(0) else Base64.getDecoder().decode(req.conditioningB64)
        } catch (_: Exception) {
            return VoltronMediaResult(
                ok = false,
                jobId = req.jobId,
                kind = req.kind,
                peerNodeId = localNodeId,
                peerDisplayName = localDisplayName,
                isSimulatedPeer = false,
                error = "invalid_conditioning_b64",
            )
        }
        if (condBytes.size > VoltronMediaRequest.MAX_CONDITIONING_BYTES) {
            return VoltronMediaResult(
                ok = false,
                jobId = req.jobId,
                kind = req.kind,
                peerNodeId = localNodeId,
                peerDisplayName = localDisplayName,
                isSimulatedPeer = false,
                conditioningBytes = condBytes.size,
                error = "conditioning_exceeds_2mb_limit",
            )
        }
        val condSha = VoltronLocalMediaWorker.sha256Hex(condBytes)

        // Fail-closed VPKE v1 verification (#914 <-> #943): whenever conditioning carries VPKE magic,
        // strictly verify header schema, payload SHA-256, [seq_len, dim] size, and FP16 finiteness.
        if (VoltronPlatoKeyPacket.hasVpkeMagic(condBytes)) {
            val vpkeErr = runCatching {
                val decoded = VoltronPlatoKeyPacket.unpackAndVerify(condBytes)
                Log.i(
                    TAG,
                    "voltron_vpke_verified job=${req.jobId} target=${decoded.header.targetId} " +
                        "shape=${decoded.header.seqLen}x${decoded.header.dim} valid=${decoded.header.validLen} " +
                        "layer=${decoded.header.sourceLayer} pre_cap=${decoded.header.preCapEmbedder} " +
                        "d2027_masked=${decoded.header.donorForbiddenCoordD2027ZeroMasked}",
                )
                null
            }.getOrElse { ex -> ex.message ?: "vpke_verification_failed" }
            if (vpkeErr != null) {
                Log.w(TAG, "voltron_vpke_rejected job=${req.jobId} err=$vpkeErr")
                return VoltronMediaResult(
                    ok = false,
                    jobId = req.jobId,
                    kind = req.kind,
                    peerNodeId = localNodeId,
                    peerDisplayName = localDisplayName,
                    isSimulatedPeer = false,
                    conditioningBytes = condBytes.size,
                    conditioningSha256 = condSha,
                    error = "vpke_invalid: $vpkeErr",
                )
            }
        }

        // Drop-in real on-device neural voice worker (Kokoro-82M INT8 ONNX, 24 kHz WAV)
        if (req.kind == VoltronMediaKind.VOICE && kokoroVoiceWorker.isModelStaged()) {
            val (wavBytes, err) = kokoroVoiceWorker.synthesizeWav(req.prompt, speed = 1.0f)
            if (wavBytes != null && wavBytes.size > 44) {
                val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
                return VoltronMediaResult(
                    ok = true,
                    jobId = req.jobId,
                    kind = req.kind,
                    peerNodeId = localNodeId,
                    peerDisplayName = localDisplayName,
                    isSimulatedPeer = false,
                    workerMode = KokoroNeuralTtsWorker.WORKER_MODE,
                    conditioningBytes = condBytes.size,
                    conditioningSha256 = condSha,
                    artifactMime = "audio/wav",
                    artifactBytes = wavBytes.size,
                    artifactSha256 = VoltronLocalMediaWorker.sha256Hex(wavBytes),
                    artifactB64 = Base64.getEncoder().encodeToString(wavBytes),
                    elapsedMs = elapsedMs,
                )
            }
            Log.w(TAG, "kokoro_voice_fallback err=$err")
        }

        // Drop-in real on-device neural image worker (SDXS-512 1-step distilled Q8_0 GGUF via stable-diffusion.cpp)
        if (req.kind == VoltronMediaKind.IMAGE && sdImageWorker.isModelStaged()) {
            val (pngBytes, err) = sdImageWorker.generatePng(
                prompt = req.prompt,
                width = req.width.coerceAtLeast(256),
                height = req.height.coerceAtLeast(256),
                seed = req.seed.toLong(),
            )
            if (pngBytes != null && pngBytes.size > 64) {
                val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
                return VoltronMediaResult(
                    ok = true,
                    jobId = req.jobId,
                    kind = req.kind,
                    peerNodeId = localNodeId,
                    peerDisplayName = localDisplayName,
                    isSimulatedPeer = false,
                    workerMode = SdNeuralImageWorker.WORKER_MODE,
                    conditioningBytes = condBytes.size,
                    conditioningSha256 = condSha,
                    artifactMime = "image/png",
                    artifactBytes = pngBytes.size,
                    artifactSha256 = VoltronLocalMediaWorker.sha256Hex(pngBytes),
                    artifactB64 = Base64.getEncoder().encodeToString(pngBytes),
                    elapsedMs = elapsedMs,
                )
            }
            Log.w(TAG, "sdxs512_image_fallback err=$err")
        }

        return VoltronLocalMediaWorker.execute(
            req = req,
            localNodeId = localNodeId,
            localDisplayName = localDisplayName,
            isSimulatedPeer = false,
        )
    }

    /**
     * Dispatches a local-LAN multimedia / Plato-Key conditioning job (`/v1/voltron/media`) to a Voltron peer.
     */
    fun dispatchPeerMediaJob(peer: VoltronNodeCapability, request: VoltronMediaRequest): VoltronMediaResult {
        if (!VoltronWireProtocol.isLocalLanIpOrLoopback(peer.hostAddress) || peer.port <= 0) {
            return VoltronMediaResult(ok = false, jobId = request.jobId, kind = request.kind, error = "Refused non-LAN Voltron media peer")
        }
        val reqBody = request.toJson().toByteArray(Charsets.UTF_8)
        val conn = (URL("http://${peer.hostAddress}:${peer.port}/v1/voltron/media").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 5_000
            readTimeout = 30_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setFixedLengthStreamingMode(reqBody.size)
        }
        return try {
            conn.outputStream.use { it.write(reqBody); it.flush() }
            val stream = if (conn.responseCode in 200..299) conn.inputStream else (conn.errorStream ?: conn.inputStream)
            val body = stream.bufferedReader(Charsets.UTF_8).readText()
            VoltronMediaResult.fromJson(body) ?: VoltronMediaResult(
                ok = false,
                jobId = request.jobId,
                kind = request.kind,
                peerNodeId = peer.nodeId,
                peerDisplayName = peer.displayName,
                isSimulatedPeer = peer.isSimulatedPeer,
                error = "Unparseable media response (HTTP ${conn.responseCode})",
            )
        } catch (ex: Exception) {
            VoltronMediaResult(
                ok = false,
                jobId = request.jobId,
                kind = request.kind,
                peerNodeId = peer.nodeId,
                peerDisplayName = peer.displayName,
                isSimulatedPeer = peer.isSimulatedPeer,
                error = ex.message ?: "Voltron media dispatch failed",
            )
        } finally {
            conn.disconnect()
        }
    }

    /**
     * Streams a real Tier 2 Inkling-2-Mini completion from a discovered local-LAN Voltron Brain peer.
     */
    fun streamPeerBrainChat(
        peer: VoltronNodeCapability,
        messages: List<ChatWireMessage>,
        thinkingMode: ThinkingMode,
        maxTokens: Int = 512,
        shouldCancel: () -> Boolean = { false },
        onDelta: (reasoning: String, content: String, liveTokS: Double) -> Unit,
    ): VoltronPeerChatResult {
        if (!VoltronWireProtocol.isLocalLanIpOrLoopback(peer.hostAddress) || peer.port <= 0) {
            return VoltronPeerChatResult(ok = false, error = "Refused non-LAN Voltron peer endpoint")
        }
        // Desktop Home GPU peers speak OpenAI /v1/chat/completions (ingine-serve), not /v1/voltron/chat.
        if (peer.hasHomeGpu || peer.deviceClass == VoltronDeviceClass.DESKTOP_GPU) {
            val hbRes = HomeBrainClient().streamChat(
                rawBaseUrl = "http://${peer.hostAddress}:${peer.port}",
                messages = messages,
                thinkingMode = thinkingMode,
                modelIdHint = peer.model,
                maxTokens = maxTokens,
                shouldCancel = shouldCancel,
                onDelta = onDelta,
            )
            return VoltronPeerChatResult(
                ok = hbRes.ok,
                content = hbRes.content,
                reasoning = hbRes.reasoning,
                generatedTokens = hbRes.completionTokens,
                tokPerSec = hbRes.achievedTokPerSec,
                ttftMs = hbRes.firstTokenTtftMs,
                peerDisplayName = peer.displayName,
                finishReason = hbRes.finishReason.ifBlank { if (hbRes.ok) "stop" else "error" },
                error = hbRes.error,
            )
        }
        val t0 = System.nanoTime()
        var firstTokMs = 0.0
        val contentBuf = StringBuilder()
        val reasonBuf = StringBuilder()
        var genTok = 0
        var tokS = 0.0
        var finish = "stop"
        var peerName = peer.displayName
        val reqBody = VoltronWireProtocol.encodeChatRequest(
            fromNode = snapshotLocalCapability().displayName,
            thinkingMode = thinkingMode,
            maxTokens = maxTokens,
            messages = messages,
        ).toByteArray(Charsets.UTF_8)
        val conn = (URL("http://${peer.hostAddress}:${peer.port}/v1/voltron/chat").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            connectTimeout = 5_000
            readTimeout = 180_000
            doOutput = true
            setRequestProperty("Content-Type", "application/json")
            setFixedLengthStreamingMode(reqBody.size)
        }
        return try {
            conn.outputStream.use { it.write(reqBody); it.flush() }
            val code = conn.responseCode
            if (code != 200) {
                return VoltronPeerChatResult(ok = false, peerDisplayName = peerName, error = "Voltron peer HTTP $code")
            }
            BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                while (true) {
                    if (shouldCancel()) {
                        finish = "canceled"
                        break
                    }
                    val line = reader.readLine() ?: break
                    if (!line.startsWith("data:")) continue
                    val payload = line.removePrefix("data:").trim()
                    if (payload.isEmpty()) continue
                    val obj = runCatching { MiniJson.parseObject(payload) }.getOrNull() ?: continue
                    if (obj["done"] == true) {
                        genTok = (obj["tokens"] as? Number)?.toInt() ?: genTok
                        tokS = (obj["tps"] as? Number)?.toDouble() ?: tokS
                        peerName = (obj["peer"] as? String)?.ifBlank { peerName } ?: peerName
                        finish = (obj["finish"] as? String)?.ifBlank { "stop" } ?: "stop"
                        val err = (obj["error"] as? String).orEmpty()
                        if (err.isNotBlank()) {
                            return VoltronPeerChatResult(ok = false, peerDisplayName = peerName, error = err)
                        }
                        break
                    }
                    val rDelta = (obj["r"] as? String).orEmpty()
                    val cDelta = (obj["c"] as? String).orEmpty()
                    val liveTps = (obj["tps"] as? Number)?.toDouble() ?: 0.0
                    if (firstTokMs == 0.0 && (rDelta.isNotEmpty() || cDelta.isNotEmpty())) {
                        firstTokMs = (System.nanoTime() - t0) / 1_000_000.0
                    }
                    if (rDelta.isNotEmpty()) reasonBuf.append(rDelta)
                    if (cDelta.isNotEmpty()) contentBuf.append(cDelta)
                    if (liveTps > 0.0) tokS = liveTps
                    onDelta(rDelta, cDelta, liveTps)
                }
            }
            Log.i(TAG, "voltron_peer_chat_client_done peer=\"$peerName\" tok=$genTok ttft_ms=${"%.1f".format(firstTokMs)} tok_s=${"%.1f".format(tokS)} finish=$finish")
            VoltronPeerChatResult(
                ok = true,
                content = contentBuf.toString(),
                reasoning = reasonBuf.toString(),
                generatedTokens = genTok,
                tokPerSec = tokS,
                ttftMs = firstTokMs,
                peerDisplayName = peerName,
                finishReason = finish,
            )
        } catch (ex: Exception) {
            Log.w(TAG, "voltron_peer_chat_client_error peer=\"$peerName\" err=${ex.message}")
            VoltronPeerChatResult(ok = false, peerDisplayName = peerName, error = ex.message ?: "Voltron peer stream failed")
        } finally {
            conn.disconnect()
        }
    }

    private fun registerAndDiscoverNsd(localPort: Int) {
        val mgr = appContext.getSystemService(Context.NSD_SERVICE) as? NsdManager ?: return
        nsdManager = mgr
        val cap = snapshotLocalCapability()
        val svcInfo = NsdServiceInfo().apply {
            serviceName = "Atlas-$localNodeId"
            serviceType = SERVICE_TYPE
            port = localPort
            setAttribute("nodeId", cap.nodeId)
            setAttribute("model", cap.model.take(24))
            setAttribute("cls", cap.deviceClass.name)
            setAttribute("ramMb", cap.totalRamMb.toString())
            setAttribute("bat", cap.batteryPct.toString())
            setAttribute("therm", cap.thermal.name)
            setAttribute("proto", VoltronNodeCapability.PROTOCOL_VERSION)
        }
        val rListener = object : NsdManager.RegistrationListener {
            override fun onServiceRegistered(info: NsdServiceInfo) {
                registeredServiceName = info.serviceName
                Log.i(TAG, "voltron_nsd_registered name=${info.serviceName} port=$localPort")
            }
            override fun onRegistrationFailed(info: NsdServiceInfo, errorCode: Int) {
                Log.w(TAG, "voltron_nsd_reg_failed code=$errorCode")
            }
            override fun onServiceUnregistered(info: NsdServiceInfo) {
                Log.i(TAG, "voltron_nsd_unregistered name=${info.serviceName}")
            }
            override fun onUnregistrationFailed(info: NsdServiceInfo, errorCode: Int) {}
        }
        regListener = rListener
        runCatching { mgr.registerService(svcInfo, NsdManager.PROTOCOL_DNS_SD, rListener) }

        val dListener = object : NsdManager.DiscoveryListener {
            override fun onDiscoveryStarted(regType: String) {
                Log.i(TAG, "voltron_nsd_discovery_started type=$regType")
            }
            override fun onServiceFound(service: NsdServiceInfo) {
                if (service.serviceName == registeredServiceName || service.serviceName == "Atlas-$localNodeId") return
                resolvePeerService(mgr, service)
            }
            override fun onServiceLost(service: NsdServiceInfo) {
                val removed = peers.entries.removeIf { (k, _) -> service.serviceName.contains(k) }
                if (removed) refreshPlan()
            }
            override fun onDiscoveryStopped(serviceType: String) {}
            override fun onStartDiscoveryFailed(serviceType: String, errorCode: Int) {
                Log.w(TAG, "voltron_nsd_disc_start_failed code=$errorCode")
            }
            override fun onStopDiscoveryFailed(serviceType: String, errorCode: Int) {}
        }
        discListener = dListener
        runCatching { mgr.discoverServices(SERVICE_TYPE, NsdManager.PROTOCOL_DNS_SD, dListener) }
    }

    @Suppress("DEPRECATION")
    private fun resolvePeerService(mgr: NsdManager, service: NsdServiceInfo) {
        runCatching {
            mgr.resolveService(service, object : NsdManager.ResolveListener {
                override fun onResolveFailed(serviceInfo: NsdServiceInfo, errorCode: Int) {
                    Log.w(TAG, "voltron_nsd_resolve_failed name=${serviceInfo.serviceName} code=$errorCode")
                }
                override fun onServiceResolved(info: NsdServiceInfo) {
                    val host = info.host?.hostAddress ?: return
                    val port = info.port
                    if (port <= 0) return
                    ioExec.execute { fetchPeerCapability(host, port) }
                }
            })
        }
    }

    private fun fetchPeerCapability(host: String, port: Int) {
        runCatching {
            val conn = (java.net.URL("http://$host:$port/v1/voltron/capability").openConnection() as java.net.HttpURLConnection).apply {
                connectTimeout = 2000
                readTimeout = 2000
                requestMethod = "GET"
            }
            try {
                if (conn.responseCode == 200) {
                    val body = conn.inputStream.bufferedReader(Charsets.UTF_8).readText()
                    val cap = VoltronNodeCapability.fromJson(body) ?: return
                    if (cap.nodeId != localNodeId) {
                        peers[cap.nodeId] = cap.copy(hostAddress = host, port = port, lastSeenMs = System.currentTimeMillis())
                        Log.i(TAG, "voltron_peer_joined node=${cap.nodeId} model=${cap.displayName} ramMb=${cap.totalRamMb} bat=${cap.batteryPct}%")
                        refreshPlan()
                    }
                }
            } finally {
                conn.disconnect()
            }
        }
    }

    private fun findLocalLanIpv4(): String? = runCatching {
        val ifaces = NetworkInterface.getNetworkInterfaces() ?: return null
        while (ifaces.hasMoreElements()) {
            val ni = ifaces.nextElement()
            if (!ni.isUp || ni.isLoopback) continue
            val addrs = ni.inetAddresses
            while (addrs.hasMoreElements()) {
                val a = addrs.nextElement()
                if (a is Inet4Address && !a.isLoopbackAddress && a.isSiteLocalAddress) {
                    return a.hostAddress
                }
            }
        }
        null
    }.getOrNull()
}
