package com.baobaozi.metacam.posevideo

import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaMuxer
import android.os.Bundle
import android.view.Surface
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean

class VideoRecorder(
    private val width: Int = 3840,
    private val height: Int = 2160,
    private val fps: Int = 30,
    private val bitrate: Int = 50_000_000,
) {
    private val codec = MediaCodec.createEncoderByType(MIME_TYPE)
    val inputSurface: Surface
    private val running = AtomicBoolean(true)
    private val lock = Object()
    private var outputFormat: MediaFormat? = null
    private var segment: Segment? = null
    private val drainThread: Thread

    init {
        val format = MediaFormat.createVideoFormat(MIME_TYPE, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        codec.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        inputSurface = codec.createInputSurface()
        codec.start()
        drainThread = Thread(::drainLoop, "posevideo-codec-drain").also { it.start() }
    }

    fun beginSegment(root: File) {
        synchronized(lock) {
            check(segment == null) { "A video segment is already active" }
            val videoDir = File(root, "video").also { it.mkdirs() }
            val muxer = MediaMuxer(
                File(videoDir, "camera2_4k.mp4").absolutePath,
                MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4,
            )
            segment = Segment(
                muxer = muxer,
                framesWriter = BufferedWriter(FileWriter(File(root, "video_frames.jsonl"))),
            )
            codec.setParameters(Bundle().apply {
                putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0)
            })
        }
    }

    fun endSegment(): Long {
        synchronized(lock) {
            val current = segment ?: return 0
            segment = null
            current.framesWriter.flush()
            current.framesWriter.close()
            if (current.started) current.muxer.stop()
            current.muxer.release()
            return current.frameCount
        }
    }

    fun shutdown() {
        endSegment()
        running.set(false)
        drainThread.join(2_000)
        codec.stop()
        codec.release()
        inputSurface.release()
    }

    fun isRecording(): Boolean = synchronized(lock) { segment != null }

    private fun drainLoop() {
        val info = MediaCodec.BufferInfo()
        while (running.get()) {
            val index = codec.dequeueOutputBuffer(info, 10_000)
            when {
                index == MediaCodec.INFO_TRY_AGAIN_LATER -> Unit
                index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> synchronized(lock) {
                    outputFormat = codec.outputFormat
                }
                index >= 0 -> {
                    val buffer = codec.getOutputBuffer(index)
                    if (buffer != null && info.size > 0) writeEncodedBuffer(buffer, info)
                    codec.releaseOutputBuffer(index, false)
                }
            }
        }
    }

    private fun writeEncodedBuffer(buffer: ByteBuffer, info: MediaCodec.BufferInfo) {
        synchronized(lock) {
            val current = segment ?: return
            val isKeyFrame = info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0
            if (!current.started) {
                if (!isKeyFrame) return
                val format = outputFormat ?: return
                current.trackIndex = current.muxer.addTrack(format)
                current.muxer.start()
                current.basePtsUs = info.presentationTimeUs
                current.started = true
            }
            val normalizedPts = info.presentationTimeUs - current.basePtsUs
            if (normalizedPts < 0) return
            buffer.position(info.offset)
            buffer.limit(info.offset + info.size)
            val outInfo = MediaCodec.BufferInfo().apply {
                set(0, info.size, normalizedPts, info.flags)
            }
            current.muxer.writeSampleData(current.trackIndex, buffer, outInfo)
            current.framesWriter.write(JSONObject().apply {
                put("mp4_pts_us", normalizedPts)
                put("codec_pts_us", info.presentationTimeUs)
                put("size", info.size)
                put("flags", info.flags)
                put("key_frame", isKeyFrame)
            }.toString())
            current.framesWriter.newLine()
            current.frameCount++
        }
    }

    private data class Segment(
        val muxer: MediaMuxer,
        val framesWriter: BufferedWriter,
        var trackIndex: Int = -1,
        var basePtsUs: Long = 0,
        var started: Boolean = false,
        var frameCount: Long = 0,
    )

    companion object {
        const val MIME_TYPE = "video/avc"
    }
}
