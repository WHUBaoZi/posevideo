package com.baobaozi.metacam.poseframe

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.view.Gravity
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import com.google.ar.core.ArCoreApk
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.NotYetAvailableException
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.acos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

class MainActivity : Activity() {
    private lateinit var surfaceView: GLSurfaceView
    private lateinit var renderer: ArCaptureRenderer
    private lateinit var statusText: TextView
    private lateinit var countText: TextView
    private lateinit var configText: TextView
    private lateinit var pathText: TextView
    private lateinit var messageText: TextView
    private lateinit var startStopButton: Button
    private lateinit var modeButton: Button

    private val mainHandler = Handler(Looper.getMainLooper())
    private val captureLock = Object()
    private var session: Session? = null
    private var backgroundThread: HandlerThread? = null
    private var backgroundHandler: Handler? = null
    private var installRequested = false
    private var captureMode = CaptureMode.AUTO
    private var isCapturing = false
    private var encodingBusy = false
    private var dataset: CaptureDataset? = null
    private var outputPath = ""
    private var lastEvaluationTimestampNs = 0L
    private var supportedConfigRecords = emptyList<CameraConfigRecord>()
    private var selectedConfigRecord: CameraConfigRecord? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        surfaceView = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
        }
        renderer = ArCaptureRenderer(
            context = this,
            displayRotationProvider = {
                displayRotationToSurface(windowManager.defaultDisplay.rotation)
            },
            captureInfoProvider = {
                synchronized(captureLock) {
                    CaptureInfo(
                        isCapturing = isCapturing,
                        frameCount = dataset?.count() ?: 0,
                        skippedCount = dataset?.skippedCount() ?: 0,
                        outputPath = outputPath,
                        captureMode = captureMode.label,
                    )
                }
            },
            frameCallback = { frame, snapshot -> maybeCaptureSynchronizedFrame(frame, snapshot) },
            statusCallback = { status ->
                mainHandler.post {
                    if (status.isCapturing) {
                        synchronized(captureLock) { dataset?.recordTrackingState(status.trackingState) }
                    }
                    updateStatus(status)
                }
            },
        )
        surfaceView.setRenderer(renderer)
        surfaceView.renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        setContentView(buildLayout())
    }

    override fun onResume() {
        super.onResume()
        if (!hasCameraPermission()) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), CAMERA_PERMISSION_CODE)
            return
        }
        startBackgroundThread()
        if (!ensureSession()) return
        try {
            session?.resume()
            surfaceView.onResume()
            renderer.setMessage("ARCore synchronized stream active")
        } catch (exc: CameraNotAvailableException) {
            renderer.setMessage("ARCore resume failed: ${exc.javaClass.simpleName}")
        }
    }

    override fun onPause() {
        super.onPause()
        stopCaptureIfNeeded()
        surfaceView.onPause()
        session?.pause()
        stopBackgroundThread()
    }

    override fun onDestroy() {
        super.onDestroy()
        session?.close()
        session = null
        renderer.session = null
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == CAMERA_PERMISSION_CODE && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            onResume()
        } else {
            toast("Camera permission is required")
        }
    }

    private fun buildLayout(): FrameLayout {
        val root = FrameLayout(this)
        root.addView(surfaceView, FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT)
        val panel = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(24, 24, 24, 24)
            setBackgroundColor(0x88000000.toInt())
        }
        statusText = label("Status: starting")
        countText = label("Frames: 0")
        configText = label("ARCore CPU stream: -")
        pathText = label("Output: -")
        messageText = label("Message: -")
        modeButton = Button(this).apply {
            text = "Mode: ${captureMode.label}"
            setOnClickListener {
                captureMode = captureMode.next()
                text = "Mode: ${captureMode.label}"
            }
        }
        startStopButton = Button(this).apply {
            text = "START"
            setOnClickListener { toggleCapture() }
        }
        panel.addView(statusText)
        panel.addView(countText)
        panel.addView(configText)
        panel.addView(pathText)
        panel.addView(messageText)
        panel.addView(modeButton)
        panel.addView(startStopButton)
        root.addView(panel, FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT,
            FrameLayout.LayoutParams.WRAP_CONTENT,
        ).apply { gravity = Gravity.TOP })
        return root
    }

    private fun label(value: String): TextView = TextView(this).apply {
        text = value
        setTextColor(0xffffffff.toInt())
        textSize = 14f
        setPadding(0, 4, 0, 4)
    }

    private fun ensureSession(): Boolean {
        if (session != null) return true
        try {
            when (ArCoreApk.getInstance().requestInstall(this, !installRequested)) {
                ArCoreApk.InstallStatus.INSTALL_REQUESTED -> {
                    installRequested = true
                    return false
                }
                ArCoreApk.InstallStatus.INSTALLED -> Unit
            }
            val newSession = Session(this)
            val filter = CameraConfigFilter(newSession).setFacingDirection(CameraConfig.FacingDirection.BACK)
            val configs = newSession.getSupportedCameraConfigs(filter)
            if (configs.isEmpty()) {
                toast("No ARCore camera configuration available")
                return false
            }
            val selected = configs
                .filter { it.fpsRange.upper >= 30 }
                .ifEmpty { configs }
                .maxWith(compareBy<CameraConfig> { it.imageSize.width.toLong() * it.imageSize.height }
                    .thenBy { it.textureSize.width.toLong() * it.textureSize.height })
            supportedConfigRecords = configs.map(::cameraConfigRecord)
                .sortedByDescending { it.cpuWidth.toLong() * it.cpuHeight }
            selectedConfigRecord = cameraConfigRecord(selected)
            newSession.cameraConfig = selected
            newSession.configure(Config(newSession).apply {
                updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                focusMode = Config.FocusMode.AUTO
            })
            session = newSession
            renderer.session = newSession
            val chosen = selectedConfigRecord!!
            configText.text = "ARCore CPU: ${chosen.cpuWidth}x${chosen.cpuHeight}; GPU: ${chosen.textureWidth}x${chosen.textureHeight}; ${chosen.fpsMin}-${chosen.fpsMax}fps"
            if (chosen.cpuWidth <= 640 && chosen.cpuHeight <= 480) {
                renderer.setMessage("Only 640x480 synchronized CPU stream is supported")
            }
            return true
        } catch (exc: Exception) {
            toast("ARCore session failed: ${exc.javaClass.simpleName}")
            return false
        }
    }

    private fun cameraConfigRecord(config: CameraConfig): CameraConfigRecord = CameraConfigRecord(
        cameraId = config.cameraId,
        cpuWidth = config.imageSize.width,
        cpuHeight = config.imageSize.height,
        textureWidth = config.textureSize.width,
        textureHeight = config.textureSize.height,
        fpsMin = config.fpsRange.lower,
        fpsMax = config.fpsRange.upper,
        selected = false,
    )

    private fun toggleCapture() {
        if (!isCapturing) {
            val selected = selectedConfigRecord ?: run {
                toast("ARCore camera configuration is not ready")
                return
            }
            val dir = createOutputDir()
            synchronized(captureLock) {
                dir.mkdirs()
                val configs = supportedConfigRecords.map {
                    it.copy(selected = it.cameraId == selected.cameraId &&
                        it.cpuWidth == selected.cpuWidth && it.cpuHeight == selected.cpuHeight &&
                        it.textureWidth == selected.textureWidth && it.textureHeight == selected.textureHeight)
                }
                dataset = CaptureDataset(dir, configs, selected.copy(selected = true)).also { it.prepare() }
                outputPath = dir.absolutePath
                lastEvaluationTimestampNs = 0L
                encodingBusy = false
                isCapturing = true
            }
            startStopButton.text = "STOP"
            pathText.text = "Output: ${dir.absolutePath}"
            renderer.setMessage("Synchronized ARCore capture started")
        } else {
            stopCaptureIfNeeded()
            startStopButton.text = "START"
            toast("Dataset finalizing")
        }
    }

    private fun stopCaptureIfNeeded() {
        val currentDataset = synchronized(captureLock) {
            if (!isCapturing) return
            isCapturing = false
            dataset
        } ?: return
        val handler = backgroundHandler
        if (handler != null) {
            handler.post {
                currentDataset.writeJsonFiles()
                mainHandler.post { renderer.setMessage("Wrote synchronized dataset") }
            }
        } else {
            currentDataset.writeJsonFiles()
        }
    }

    private fun maybeCaptureSynchronizedFrame(frame: Frame, snapshot: PoseSnapshot) {
        if (snapshot.trackingState != TrackingState.TRACKING.name) return
        val currentDataset: CaptureDataset
        val previous: FrameRecord?
        synchronized(captureLock) {
            if (!isCapturing || encodingBusy) return
            val interval = captureMode.intervalNs
            if (lastEvaluationTimestampNs != 0L && frame.timestamp - lastEvaluationTimestampNs < interval) return
            lastEvaluationTimestampNs = frame.timestamp
            currentDataset = dataset ?: return
            previous = currentDataset.lastRecord()
        }
        val motion = previous?.let { poseMotion(it.transformMatrix, snapshot.transformMatrix) }
        val rejectReason = motionRejectReason(motion)
        if (rejectReason != null) {
            currentDataset.recordSkip(rejectReason)
            renderer.setMessage(rejectReason.replace('_', ' '))
            return
        }

        val image = try {
            frame.acquireCameraImage()
        } catch (_: NotYetAvailableException) {
            currentDataset.recordSkip("cpu_image_not_yet_available")
            return
        } catch (exc: Exception) {
            currentDataset.recordSkip("cpu_image_acquire_failed")
            renderer.setMessage("CPU image failed: ${exc.javaClass.simpleName}")
            return
        }
        val copied = try {
            ImageUtils.copyYuv420888(image)
        } finally {
            image.close()
        }
        val imageTimestamp = copied.timestampNs
        val frameTimestamp = frame.timestamp
        val poseDelta = imageTimestamp - frameTimestamp
        val acquisitionMonotonicNs = SystemClock.elapsedRealtimeNanos()
        val intrinsics = snapshot.intrinsics
        synchronized(captureLock) {
            if (!isCapturing || encodingBusy) return
            encodingBusy = true
        }
        val handler = backgroundHandler ?: run {
            synchronized(captureLock) { encodingBusy = false }
            return
        }
        val imageIndex = currentDataset.reserveFrameIndex()
        val relativePath = "images/frame_%06d.jpg".format(imageIndex)
        handler.post {
            try {
                val jpeg = ImageUtils.yuv420ToJpeg(copied, JPEG_QUALITY)
                File(currentDataset.imagesDir, File(relativePath).name).writeBytes(jpeg)
                currentDataset.add(FrameRecord(
                    filePath = relativePath,
                    arcoreTimestampNs = frameTimestamp,
                    matchedArcoreTimestampNs = frameTimestamp,
                    monotonicTimestampNs = acquisitionMonotonicNs,
                    requestTimestampNs = acquisitionMonotonicNs,
                    imageTimestampNs = imageTimestamp,
                    poseMatchDeltaNs = poseDelta,
                    trackingState = snapshot.trackingState,
                    deltaTranslationM = motion?.translationM,
                    deltaRotationDeg = motion?.rotationDeg,
                    transformMatrix = snapshot.transformMatrix,
                    intrinsics = intrinsics,
                    arcoreIntrinsics = intrinsics,
                ))
                renderer.setMessage("Saved ${File(relativePath).name} ${copied.width}x${copied.height}")
            } catch (exc: Exception) {
                currentDataset.recordSkip("jpeg_encode_failed")
                renderer.setMessage("JPEG encode failed: ${exc.javaClass.simpleName}")
            } finally {
                synchronized(captureLock) { encodingBusy = false }
            }
        }
    }

    private fun updateStatus(status: RenderStatus) {
        statusText.text = "Status: ${status.trackingState} ${if (status.isCapturing) "(capturing)" else ""}"
        countText.text = "Frames: ${status.frameCount} saved / ${status.skippedCount} skipped"
        if (status.outputPath.isNotBlank()) pathText.text = "Output: ${status.outputPath}"
        modeButton.text = "Mode: ${status.captureMode.ifBlank { captureMode.label }}"
        if (status.message.isNotBlank()) messageText.text = "Message: ${status.message}"
    }

    private fun motionRejectReason(motion: PoseMotion?): String? {
        if (motion == null) return null
        if (motion.rotationDeg > MAX_DELTA_ROTATION_DEG || motion.translationM > MAX_DELTA_TRANSLATION_M) {
            return "motion_too_fast"
        }
        if (captureMode == CaptureMode.AUTO &&
            motion.rotationDeg < MIN_DELTA_ROTATION_DEG &&
            motion.translationM < MIN_DELTA_TRANSLATION_M
        ) return "motion_too_small"
        return null
    }

    private fun poseMotion(a: FloatArray, b: FloatArray): PoseMotion {
        val dx = b[12] - a[12]
        val dy = b[13] - a[13]
        val dz = b[14] - a[14]
        val translation = sqrt((dx * dx + dy * dy + dz * dz).toDouble())
        val trace = dotCol(a, 0, b, 0) + dotCol(a, 1, b, 1) + dotCol(a, 2, b, 2)
        val cosAngle = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
        return PoseMotion(translation, Math.toDegrees(acos(cosAngle)))
    }

    private fun dotCol(a: FloatArray, aCol: Int, b: FloatArray, bCol: Int): Double {
        var value = 0.0
        for (row in 0 until 3) value += a[aCol * 4 + row] * b[bCol * 4 + row]
        return value
    }

    private fun startBackgroundThread() {
        if (backgroundThread != null) return
        backgroundThread = HandlerThread("arcore-capture-encoder").also { it.start() }
        backgroundHandler = Handler(backgroundThread!!.looper)
    }

    private fun stopBackgroundThread() {
        backgroundThread?.quitSafely()
        try {
            backgroundThread?.join()
        } catch (_: InterruptedException) {
        }
        backgroundThread = null
        backgroundHandler = null
    }

    private fun hasCameraPermission(): Boolean =
        checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun createOutputDir(): File {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val root = getExternalFilesDir(null) ?: filesDir
        return File(root, "PoseFrame_$stamp")
    }

    private fun toast(message: String) = Toast.makeText(this, message, Toast.LENGTH_LONG).show()

    private data class PoseMotion(val translationM: Double, val rotationDeg: Double)

    private enum class CaptureMode(val label: String, val intervalNs: Long) {
        AUTO("Auto keyframe", 500_000_000L),
        FPS_1("1fps", 1_000_000_000L),
        FPS_2("2fps", 500_000_000L),
        FPS_5("5fps", 200_000_000L);

        fun next(): CaptureMode = entries[(ordinal + 1) % entries.size]
    }

    companion object {
        private const val CAMERA_PERMISSION_CODE = 42
        private const val JPEG_QUALITY = 94
        private const val MIN_DELTA_TRANSLATION_M = 0.03
        private const val MAX_DELTA_TRANSLATION_M = 0.35
        private const val MIN_DELTA_ROTATION_DEG = 3.0
        private const val MAX_DELTA_ROTATION_DEG = 18.0
    }
}
