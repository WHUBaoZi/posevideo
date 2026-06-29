package com.baobaozi.metacam.poseframe

import org.json.JSONArray
import org.json.JSONObject
import java.io.File

data class CameraIntrinsicsRecord(
    val width: Int,
    val height: Int,
    val flX: Float,
    val flY: Float,
    val cx: Float,
    val cy: Float,
)

data class CameraConfigRecord(
    val cameraId: String,
    val cpuWidth: Int,
    val cpuHeight: Int,
    val textureWidth: Int,
    val textureHeight: Int,
    val fpsMin: Int,
    val fpsMax: Int,
    val selected: Boolean,
) {
    fun toJson(): JSONObject = JSONObject().apply {
        put("camera_id", cameraId)
        put("cpu_width", cpuWidth)
        put("cpu_height", cpuHeight)
        put("texture_width", textureWidth)
        put("texture_height", textureHeight)
        put("fps_min", fpsMin)
        put("fps_max", fpsMax)
        put("selected", selected)
    }
}

data class FrameRecord(
    val filePath: String,
    val arcoreTimestampNs: Long,
    val matchedArcoreTimestampNs: Long,
    val monotonicTimestampNs: Long,
    val requestTimestampNs: Long,
    val imageTimestampNs: Long,
    val poseMatchDeltaNs: Long,
    val trackingState: String,
    val deltaTranslationM: Double?,
    val deltaRotationDeg: Double?,
    val transformMatrix: FloatArray,
    val intrinsics: CameraIntrinsicsRecord,
    val arcoreIntrinsics: CameraIntrinsicsRecord,
) {
    fun transformRows(): JSONArray {
        val rows = JSONArray()
        for (row in 0 until 4) {
            val values = JSONArray()
            for (col in 0 until 4) {
                values.put(transformMatrix[col * 4 + row].toDouble())
            }
            rows.put(values)
        }
        return rows
    }
}

class CaptureDataset(
    private val rootDir: File,
    private val supportedCameraConfigs: List<CameraConfigRecord> = emptyList(),
    private val selectedCameraConfig: CameraConfigRecord? = null,
) {
    val imagesDir = File(rootDir, "images")
    private val records = mutableListOf<FrameRecord>()
    private val skipCounts = linkedMapOf<String, Int>()
    private val trackingStateCounts = linkedMapOf<String, Int>()
    private var nextFrameIndex = 1

    fun prepare() {
        imagesDir.mkdirs()
    }

    @Synchronized
    fun add(record: FrameRecord) {
        records.add(record)
    }

    @Synchronized
    fun count(): Int = records.size

    @Synchronized
    fun skippedCount(): Int = skipCounts.values.sum()

    @Synchronized
    fun lastRecord(): FrameRecord? = records.lastOrNull()

    @Synchronized
    fun reserveFrameIndex(): Int = nextFrameIndex++

    @Synchronized
    fun recordSkip(reason: String) {
        skipCounts[reason] = (skipCounts[reason] ?: 0) + 1
    }

    @Synchronized
    fun recordTrackingState(state: String) {
        trackingStateCounts[state] = (trackingStateCounts[state] ?: 0) + 1
    }

    @Synchronized
    fun writeJsonFiles() {
        if (records.isEmpty()) {
            File(rootDir, "capture_report.json").writeText(buildReport().toString(2))
            return
        }
        val first = records.first().intrinsics
        val transforms = JSONObject()
        transforms.put("camera_model", "PINHOLE")
        transforms.put("fl_x", first.flX.toDouble())
        transforms.put("fl_y", first.flY.toDouble())
        transforms.put("cx", first.cx.toDouble())
        transforms.put("cy", first.cy.toDouble())
        transforms.put("w", first.width)
        transforms.put("h", first.height)
        transforms.put("frames", JSONArray().also { frames ->
            records.forEach { record ->
                frames.put(JSONObject().apply {
                    put("file_path", record.filePath)
                    put("transform_matrix", record.transformRows())
                    put("fl_x", record.intrinsics.flX.toDouble())
                    put("fl_y", record.intrinsics.flY.toDouble())
                    put("cx", record.intrinsics.cx.toDouble())
                    put("cy", record.intrinsics.cy.toDouble())
                    put("w", record.intrinsics.width)
                    put("h", record.intrinsics.height)
                })
            }
        })
        File(rootDir, "transforms.json").writeText(transforms.toString(2))

        val metadata = JSONObject()
        metadata.put("format", "metacam_arcore_capture_v2")
        metadata.put("image_source", "arcore_highres_cpu_image")
        metadata.put("frame_count", records.size)
        metadata.put("root", rootDir.absolutePath)
        selectedCameraConfig?.let { metadata.put("selected_camera_config", it.toJson()) }
        metadata.put("frames", JSONArray().also { frames ->
            records.forEach { record ->
                frames.put(JSONObject().apply {
                    put("file_path", record.filePath)
                    put("arcore_timestamp_ns", record.arcoreTimestampNs)
                    put("matched_arcore_timestamp_ns", record.matchedArcoreTimestampNs)
                    put("monotonic_timestamp_ns", record.monotonicTimestampNs)
                    put("request_timestamp_ns", record.requestTimestampNs)
                    put("image_timestamp_ns", record.imageTimestampNs)
                    put("pose_match_delta_ns", record.poseMatchDeltaNs)
                    put("tracking_state", record.trackingState)
                    record.deltaTranslationM?.let { put("delta_translation_m", it) }
                    record.deltaRotationDeg?.let { put("delta_rotation_deg", it) }
                    put("width", record.intrinsics.width)
                    put("height", record.intrinsics.height)
                    put("fl_x", record.intrinsics.flX.toDouble())
                    put("fl_y", record.intrinsics.flY.toDouble())
                    put("cx", record.intrinsics.cx.toDouble())
                    put("cy", record.intrinsics.cy.toDouble())
                    put("arcore_width", record.arcoreIntrinsics.width)
                    put("arcore_height", record.arcoreIntrinsics.height)
                    put("arcore_fl_x", record.arcoreIntrinsics.flX.toDouble())
                    put("arcore_fl_y", record.arcoreIntrinsics.flY.toDouble())
                    put("arcore_cx", record.arcoreIntrinsics.cx.toDouble())
                    put("arcore_cy", record.arcoreIntrinsics.cy.toDouble())
                })
            }
        })
        File(rootDir, "metadata.json").writeText(metadata.toString(2))
        File(rootDir, "capture_report.json").writeText(buildReport().toString(2))
    }

    private fun buildReport(): JSONObject {
        val report = JSONObject()
        report.put("format", "metacam_arcore_capture_report_v2")
        report.put("frame_count", records.size)
        report.put("skipped_count", skippedCount())
        report.put("skip_counts", JSONObject().also { obj ->
            skipCounts.forEach { (reason, count) -> obj.put(reason, count) }
        })
        report.put("tracking_state_counts", JSONObject().also { obj ->
            trackingStateCounts.forEach { (state, count) -> obj.put(state, count) }
        })
        report.put("supported_camera_configs", JSONArray().also { configs ->
            supportedCameraConfigs.forEach { configs.put(it.toJson()) }
        })
        selectedCameraConfig?.let { report.put("selected_camera_config", it.toJson()) }
        if (records.isNotEmpty()) {
            report.put("image_size", "${records.first().intrinsics.width}x${records.first().intrinsics.height}")
            report.put("image_interval_sec", summarize(records.zipWithNext().map {
                (it.second.imageTimestampNs - it.first.imageTimestampNs).toDouble() / 1e9
            }))
            report.put("pose_match_delta_ms", summarize(records.map { kotlin.math.abs(it.poseMatchDeltaNs).toDouble() / 1e6 }))
            report.put("delta_translation_m", summarize(records.mapNotNull { it.deltaTranslationM }))
            report.put("delta_rotation_deg", summarize(records.mapNotNull { it.deltaRotationDeg }))
        }
        return report
    }

    private fun summarize(values: List<Double>): JSONObject {
        val obj = JSONObject()
        if (values.isEmpty()) {
            obj.put("count", 0)
            return obj
        }
        val sorted = values.sorted()
        obj.put("count", sorted.size)
        obj.put("min", sorted.first())
        obj.put("median", sorted[sorted.size / 2])
        obj.put("mean", sorted.sum() / sorted.size)
        obj.put("max", sorted.last())
        return obj
    }
}
