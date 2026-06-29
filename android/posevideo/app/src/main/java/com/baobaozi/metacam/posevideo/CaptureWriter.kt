package com.baobaozi.metacam.posevideo

import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter

class CaptureWriter(
    val root: File,
    private val sessionJson: JSONObject,
) {
    private val poseWriter: BufferedWriter
    private val cameraWriter: BufferedWriter
    private val trackingCounts = linkedMapOf<String, Int>()
    private var poseCount = 0L
    private var cameraFrameCount = 0L
    private var unlockedColorFrameCount = 0L
    private var startedAtNs = 0L
    private var endedAtNs = 0L
    private val errors = mutableListOf<String>()

    init {
        root.mkdirs()
        poseWriter = BufferedWriter(FileWriter(File(root, "arcore_poses.jsonl")))
        cameraWriter = BufferedWriter(FileWriter(File(root, "camera_frames.jsonl")))
        File(root, "session.json").writeText(sessionJson.toString(2))
    }

    @Synchronized
    fun start(timestampNs: Long) {
        startedAtNs = timestampNs
    }

    @Synchronized
    fun writePose(json: JSONObject) {
        poseWriter.write(json.toString())
        poseWriter.newLine()
        poseCount++
        val state = json.optString("tracking_state", "UNKNOWN")
        trackingCounts[state] = (trackingCounts[state] ?: 0) + 1
    }

    @Synchronized
    fun writeCameraFrame(json: JSONObject) {
        cameraWriter.write(json.toString())
        cameraWriter.newLine()
        cameraFrameCount++
        if (!json.optBoolean("ae_locked", false) || !json.optBoolean("awb_locked", false)) {
            unlockedColorFrameCount++
        }
    }

    @Synchronized
    fun recordError(message: String) {
        errors.add(message)
    }

    @Synchronized
    fun finish(timestampNs: Long, videoFrameCount: Long? = null) {
        endedAtNs = timestampNs
        poseWriter.flush()
        cameraWriter.flush()
        poseWriter.close()
        cameraWriter.close()
        val report = JSONObject().apply {
            put("format", "posevideo_capture_report_v1")
            put("success", errors.isEmpty() && unlockedColorFrameCount == 0L)
            put("started_at_monotonic_ns", startedAtNs)
            put("ended_at_monotonic_ns", endedAtNs)
            put("duration_sec", (endedAtNs - startedAtNs).coerceAtLeast(0) / 1e9)
            put("arcore_pose_count", poseCount)
            put("camera_frame_count", cameraFrameCount)
            put("unlocked_color_frame_count", unlockedColorFrameCount)
            videoFrameCount?.let { put("video_frame_count", it) }
            put("tracking_state_counts", JSONObject().also { counts ->
                trackingCounts.forEach { (key, value) -> counts.put(key, value) }
            })
            put("errors", JSONArray(errors))
        }
        File(root, "capture_report.json").writeText(report.toString(2))
    }
}
