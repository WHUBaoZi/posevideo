package com.baobaozi.metacam.posevideo

import android.content.Context
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.view.Surface
import com.google.ar.core.Camera
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import org.json.JSONArray
import org.json.JSONObject
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

class PoseVideoRenderer(
    context: Context,
    private val displayRotationProvider: () -> Int,
    private val textureReadyCallback: (Int) -> Unit,
    private val poseCallback: (JSONObject) -> Unit,
    private val statusCallback: (String) -> Unit,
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

    fun textureId(): Int = backgroundRenderer.textureId

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 1f)
        backgroundRenderer.createOnGlThread()
        textureReadyCallback(backgroundRenderer.textureId)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewportWidth = width.coerceAtLeast(1)
        viewportHeight = height.coerceAtLeast(1)
        GLES20.glViewport(0, 0, viewportWidth, viewportHeight)
        session?.setDisplayGeometry(displayRotationProvider(), viewportWidth, viewportHeight)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
        val arSession = session ?: return
        if (!textureAttached) {
            arSession.setCameraTextureName(backgroundRenderer.textureId)
            arSession.setDisplayGeometry(displayRotationProvider(), viewportWidth, viewportHeight)
            textureAttached = true
        }
        val frame = try {
            arSession.update()
        } catch (exc: Exception) {
            statusCallback("AR update failed: ${exc.javaClass.simpleName}")
            return
        }
        backgroundRenderer.draw(frame)
        val camera = frame.camera
        statusCallback(camera.trackingState.name)
        poseCallback(poseJson(frame, camera))
    }

    private fun poseJson(frame: Frame, camera: Camera): JSONObject {
        val matrix = FloatArray(16)
        camera.pose.toMatrix(matrix, 0)
        val image = camera.imageIntrinsics
        val texture = camera.textureIntrinsics
        return JSONObject().apply {
            put("timestamp_ns", frame.timestamp)
            put("tracking_state", camera.trackingState.name)
            put("transform_matrix", matrixJson(matrix))
            put("image_intrinsics", intrinsicsJson(image.imageDimensions, image.focalLength, image.principalPoint))
            put("texture_intrinsics", intrinsicsJson(
                texture.imageDimensions,
                texture.focalLength,
                texture.principalPoint,
            ))
            put("tracking", camera.trackingState == TrackingState.TRACKING)
        }
    }

    private fun matrixJson(matrix: FloatArray): JSONArray = JSONArray().also { rows ->
        for (row in 0 until 4) {
            rows.put(JSONArray().also { values ->
                for (col in 0 until 4) values.put(matrix[col * 4 + row].toDouble())
            })
        }
    }

    private fun intrinsicsJson(
        dimensions: IntArray,
        focal: FloatArray,
        principal: FloatArray,
    ): JSONObject = JSONObject().apply {
        put("width", dimensions[0])
        put("height", dimensions[1])
        put("fl_x", focal[0].toDouble())
        put("fl_y", focal[1].toDouble())
        put("cx", principal[0].toDouble())
        put("cy", principal[1].toDouble())
    }
}

fun displayRotationToSurface(rotation: Int): Int = when (rotation) {
    Surface.ROTATION_0 -> Surface.ROTATION_0
    Surface.ROTATION_90 -> Surface.ROTATION_90
    Surface.ROTATION_180 -> Surface.ROTATION_180
    Surface.ROTATION_270 -> Surface.ROTATION_270
    else -> Surface.ROTATION_0
}
