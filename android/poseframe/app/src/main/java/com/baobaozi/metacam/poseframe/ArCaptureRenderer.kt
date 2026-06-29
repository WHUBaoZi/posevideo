package com.baobaozi.metacam.poseframe

import android.content.Context
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.SystemClock
import android.view.Surface
import com.google.ar.core.Camera
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

data class CaptureInfo(
    val isCapturing: Boolean = false,
    val frameCount: Int = 0,
    val skippedCount: Int = 0,
    val outputPath: String = "",
    val captureMode: String = "",
)

data class RenderStatus(
    val trackingState: String = "NO_SESSION",
    val isCapturing: Boolean = false,
    val frameCount: Int = 0,
    val skippedCount: Int = 0,
    val outputPath: String = "",
    val captureMode: String = "",
    val message: String = "",
)

data class PoseSnapshot(
    val arcoreTimestampNs: Long,
    val monotonicTimestampNs: Long,
    val transformMatrix: FloatArray,
    val intrinsics: CameraIntrinsicsRecord,
    val trackingState: String,
)

class ArCaptureRenderer(
    private val context: Context,
    private val displayRotationProvider: () -> Int,
    private val captureInfoProvider: () -> CaptureInfo,
    private val frameCallback: (Frame, PoseSnapshot) -> Unit,
    private val statusCallback: (RenderStatus) -> Unit,
) : GLSurfaceView.Renderer {
    @Volatile
    var session: Session? = null
        set(value) {
            field = value
            textureAttached = false
        }

    private val backgroundRenderer = BackgroundRenderer(context)
    private var textureAttached = false
    private var viewportWidth = 1
    private var viewportHeight = 1

    private var lastStatusNs = 0L
    private var lastMessage = ""
    @Volatile
    private var latestPose: PoseSnapshot? = null

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        backgroundRenderer.createOnGlThread()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewportWidth = width.coerceAtLeast(1)
        viewportHeight = height.coerceAtLeast(1)
        GLES20.glViewport(0, 0, viewportWidth, viewportHeight)
        session?.setDisplayGeometry(displayRotationProvider(), viewportWidth, viewportHeight)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val arSession = session ?: run {
            publishStatus("NO_SESSION")
            return
        }
        if (!textureAttached) {
            arSession.setCameraTextureName(backgroundRenderer.textureId)
            arSession.setDisplayGeometry(displayRotationProvider(), viewportWidth, viewportHeight)
            textureAttached = true
        }
        val frame = try {
            arSession.update()
        } catch (exc: Exception) {
            lastMessage = "AR update failed: ${exc.javaClass.simpleName}"
            publishStatus("ERROR")
            return
        }
        backgroundRenderer.draw(frame)
        val camera = frame.camera
        val state = camera.trackingState.name
        val snapshot = updateLatestPose(frame, camera)
        if (snapshot != null) frameCallback(frame, snapshot)
        publishStatus(state)
    }

    fun latestPoseSnapshot(): PoseSnapshot? {
        val snapshot = latestPose ?: return null
        return snapshot.copy(transformMatrix = snapshot.transformMatrix.copyOf())
    }

    fun setMessage(message: String) {
        lastMessage = message
    }

    private fun updateLatestPose(frame: Frame, camera: Camera): PoseSnapshot? {
        if (camera.trackingState != TrackingState.TRACKING) return null
        val intrinsics = camera.imageIntrinsics
        val dims = intrinsics.imageDimensions
        val focal = intrinsics.focalLength
        val principal = intrinsics.principalPoint
        val transform = FloatArray(16)
        camera.pose.toMatrix(transform, 0)
        latestPose = PoseSnapshot(
            arcoreTimestampNs = frame.timestamp,
            monotonicTimestampNs = SystemClock.elapsedRealtimeNanos(),
            transformMatrix = transform,
            intrinsics = CameraIntrinsicsRecord(
                width = dims[0],
                height = dims[1],
                flX = focal[0],
                flY = focal[1],
                cx = principal[0],
                cy = principal[1],
            ),
            trackingState = camera.trackingState.name,
        )
        return latestPose?.copy(transformMatrix = latestPose!!.transformMatrix.copyOf())
    }

    private fun publishStatus(trackingState: String) {
        val now = SystemClock.elapsedRealtimeNanos()
        if (now - lastStatusNs < 200_000_000L) return
        lastStatusNs = now
        val captureInfo = captureInfoProvider()
        val snapshot = RenderStatus(
            trackingState = trackingState,
            isCapturing = captureInfo.isCapturing,
            frameCount = captureInfo.frameCount,
            skippedCount = captureInfo.skippedCount,
            outputPath = captureInfo.outputPath,
            captureMode = captureInfo.captureMode,
            message = lastMessage,
        )
        statusCallback(snapshot)
    }
}

fun displayRotationToSurface(rotation: Int): Int {
    return when (rotation) {
        Surface.ROTATION_0 -> Surface.ROTATION_0
        Surface.ROTATION_90 -> Surface.ROTATION_90
        Surface.ROTATION_180 -> Surface.ROTATION_180
        Surface.ROTATION_270 -> Surface.ROTATION_270
        else -> Surface.ROTATION_0
    }
}
