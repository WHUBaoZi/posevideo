package com.baobaozi.metacam.posevideo

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Rect
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.ColorSpaceTransform
import android.hardware.camera2.params.RggbChannelVector
import android.media.MediaCodec
import android.media.MediaCodecList
import android.media.MediaFormat
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Range
import android.util.Size
import android.view.Gravity
import android.view.Surface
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
import com.google.ar.core.Session
import com.google.ar.core.SharedCamera
import com.google.ar.core.exceptions.CameraNotAvailableException
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.EnumSet
import java.util.Locale

class MainActivity : Activity() {
    private lateinit var surfaceView: GLSurfaceView
    private lateinit var renderer: PoseVideoRenderer
    private lateinit var statusText: TextView
    private lateinit var countsText: TextView
    private lateinit var capabilityText: TextView
    private lateinit var outputText: TextView
    private lateinit var messageText: TextView
    private lateinit var startStopButton: Button

    private val mainHandler = Handler(Looper.getMainLooper())
    private val stateLock = Object()
    private var backgroundThread: HandlerThread? = null
    private var backgroundHandler: Handler? = null
    private var installRequested = false
    private var textureReady = false

    private var sharedSession: Session? = null
    private var sharedCamera: SharedCamera? = null
    private var cameraManager: CameraManager? = null
    private var cameraDevice: CameraDevice? = null
    private var captureSession: CameraCaptureSession? = null
    private var previewBuilder: CaptureRequest.Builder? = null
    private var cameraId: String? = null
    private var cameraCharacteristics: CameraCharacteristics? = null
    private var recorder: VideoRecorder? = null
    private var sessionTemplate: JSONObject? = null
    private var arcoreActive = false
    private var cameraSessionActive = false

    private var recording = false
    private var lockingForRecording = false
    private var startingLockedRecording = false
    private var lockStableFrames = 0
    private var lastLockFrameNumber = -1L
    private var writer: CaptureWriter? = null
    private var outputPath = ""
    private var latestTrackingState = "NO_SESSION"
    private var poseCount = 0L
    private var cameraFrameCount = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        surfaceView = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
        }
        renderer = PoseVideoRenderer(
            context = this,
            displayRotationProvider = {
                displayRotationToSurface(windowManager.defaultDisplay.rotation)
            },
            textureReadyCallback = {
                textureReady = true
                mainHandler.post { openSharedCameraIfReady() }
            },
            poseCallback = ::onArcorePose,
            statusCallback = { state ->
                latestTrackingState = state
                mainHandler.post { updateUi() }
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
        surfaceView.onResume()
        openSharedCameraIfReady()
    }

    override fun onPause() {
        stopRecording()
        surfaceView.onPause()
        pauseArcore()
        closeCamera()
        recorder?.shutdown()
        recorder = null
        stopBackgroundThread()
        super.onPause()
    }

    override fun onDestroy() {
        sharedSession?.close()
        sharedSession = null
        renderer.session = null
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == CAMERA_PERMISSION_CODE &&
            grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED
        ) {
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
        countsText = label("ARCore poses: 0 / Camera2 frames: 0")
        capabilityText = label("4K capability: checking")
        outputText = label("Output: -")
        messageText = label("Message: -")
        startStopButton = Button(this).apply {
            text = "START 4K"
            isEnabled = false
            setOnClickListener {
                if (recording || lockingForRecording || startingLockedRecording) {
                    stopRecording()
                } else {
                    startRecording()
                }
            }
        }
        panel.addView(statusText)
        panel.addView(countsText)
        panel.addView(capabilityText)
        panel.addView(outputText)
        panel.addView(messageText)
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

    private fun openSharedCameraIfReady() {
        if (!textureReady || cameraDevice != null || backgroundHandler == null || !hasCameraPermission()) return
        try {
            ensureSharedSession()
            val session = sharedSession ?: return
            val shared = sharedCamera ?: return
            val id = cameraId ?: return
            val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
            cameraManager = manager
            val characteristics = manager.getCameraCharacteristics(id)
            cameraCharacteristics = characteristics
            requireExact4kSupport(characteristics)
            val videoRecorder = VideoRecorder()
            recorder = videoRecorder
            shared.setAppSurfaces(id, listOf(videoRecorder.inputSurface))
            sessionTemplate = buildSessionJson(characteristics, session.cameraConfig)
            val wrapped = shared.createARDeviceStateCallback(cameraDeviceCallback, backgroundHandler)
            manager.openCamera(id, wrapped, backgroundHandler)
            mainHandler.post {
                capabilityText.text = "4K capability: 3840x2160@30 H.264 available"
                messageText.text = "Message: opening official SharedCamera session"
            }
        } catch (exc: Exception) {
            val message = "4K SharedCamera setup failed: ${exc.message ?: exc.javaClass.simpleName}"
            writeStartupFailure(message)
            mainHandler.post {
                capabilityText.text = "4K capability: unsupported"
                messageText.text = "Message: $message"
                startStopButton.isEnabled = false
            }
        }
    }

    private fun ensureSharedSession() {
        if (sharedSession != null) return
        when (ArCoreApk.getInstance().requestInstall(this, !installRequested)) {
            ArCoreApk.InstallStatus.INSTALL_REQUESTED -> {
                installRequested = true
                return
            }
            ArCoreApk.InstallStatus.INSTALLED -> Unit
        }
        val session = Session(this, EnumSet.of(Session.Feature.SHARED_CAMERA))
        val configs = session.getSupportedCameraConfigs(
            CameraConfigFilter(session).setFacingDirection(CameraConfig.FacingDirection.BACK)
        )
        val lowLoad = configs
            .filter { it.fpsRange.upper >= 30 }
            .minWithOrNull(compareBy<CameraConfig> {
                it.imageSize.width.toLong() * it.imageSize.height
            }.thenBy { it.textureSize.width.toLong() * it.textureSize.height })
            ?: throw IllegalStateException("No 30fps rear ARCore camera configuration")
        session.cameraConfig = lowLoad
        session.configure(Config(session).apply {
            updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
            focusMode = Config.FocusMode.AUTO
        })
        sharedSession = session
        sharedCamera = session.sharedCamera
        cameraId = lowLoad.cameraId
        renderer.session = session
    }

    private fun requireExact4kSupport(characteristics: CameraCharacteristics) {
        val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
            ?: throw IllegalStateException("Camera stream configuration map unavailable")
        val codecSizes = map.getOutputSizes(MediaCodec::class.java)?.toList().orEmpty()
        if (codecSizes.none { it.width == VIDEO_WIDTH && it.height == VIDEO_HEIGHT }) {
            throw IllegalStateException("Camera2 does not advertise 3840x2160 MediaCodec output")
        }
        val frameDurationNs = map.getOutputMinFrameDuration(
            MediaCodec::class.java,
            Size(VIDEO_WIDTH, VIDEO_HEIGHT),
        )
        if (frameDurationNs <= 0L || frameDurationNs > 1_000_000_000L / VIDEO_FPS) {
            throw IllegalStateException(
                "Camera2 does not advertise 3840x2160 at 30fps " +
                    "(min frame duration ${frameDurationNs}ns)"
            )
        }
        val format = MediaFormat.createVideoFormat(VideoRecorder.MIME_TYPE, VIDEO_WIDTH, VIDEO_HEIGHT)
        val codecInfo = MediaCodecList(MediaCodecList.REGULAR_CODECS).findEncoderForFormat(format)
            ?: throw IllegalStateException("No H.264 encoder for 3840x2160")
        val capabilities = MediaCodecList(MediaCodecList.ALL_CODECS).codecInfos
            .firstOrNull { it.name == codecInfo }
            ?.getCapabilitiesForType(VideoRecorder.MIME_TYPE)
            ?.videoCapabilities
            ?: throw IllegalStateException("H.264 encoder capabilities unavailable")
        if (!capabilities.areSizeAndRateSupported(VIDEO_WIDTH, VIDEO_HEIGHT, VIDEO_FPS.toDouble())) {
            throw IllegalStateException("H.264 encoder does not support 3840x2160@30")
        }
    }

    private fun createCaptureSession() {
        val device = cameraDevice ?: return
        val session = sharedSession ?: return
        val shared = sharedCamera ?: return
        val videoSurface = recorder?.inputSurface ?: return
        val handler = backgroundHandler ?: return
        try {
            session.setCameraTextureName(renderer.textureId())
            val surfaces = shared.arCoreSurfaces.toMutableList().apply { add(videoSurface) }
            previewBuilder = device.createCaptureRequest(CameraDevice.TEMPLATE_RECORD).apply {
                surfaces.forEach(::addTarget)
                set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
                set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
                set(CaptureRequest.CONTROL_AE_LOCK, false)
                set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)
                set(CaptureRequest.CONTROL_AWB_LOCK, false)
                set(CaptureRequest.CONTROL_EFFECT_MODE, CaptureRequest.CONTROL_EFFECT_MODE_OFF)
                set(CaptureRequest.CONTROL_SCENE_MODE, CaptureRequest.CONTROL_SCENE_MODE_DISABLED)
                set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(VIDEO_FPS, VIDEO_FPS))
                set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
                set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                    CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF)
            }
            val wrapped = shared.createARSessionStateCallback(cameraSessionCallback, handler)
            device.createCaptureSession(surfaces, wrapped, handler)
        } catch (exc: Exception) {
            handleRuntimeFailure("4K capture session creation failed", exc)
        }
    }

    private fun setRepeatingRequest() {
        val request = previewBuilder?.build() ?: return
        val session = captureSession ?: return
        try {
            session.setRepeatingRequest(request, cameraCaptureCallback, backgroundHandler)
        } catch (exc: CameraAccessException) {
            handleRuntimeFailure("setRepeatingRequest failed", exc)
        }
    }

    private fun resumeArcore() {
        if (arcoreActive) return
        val session = sharedSession ?: return
        try {
            session.resume()
            arcoreActive = true
            sharedCamera?.setCaptureCallback(cameraCaptureCallback, backgroundHandler)
        } catch (exc: CameraNotAvailableException) {
            handleRuntimeFailure("ARCore resume failed", exc)
        }
    }

    private fun pauseArcore() {
        if (!arcoreActive) return
        sharedSession?.pause()
        arcoreActive = false
    }

    private fun startRecording() {
        if (!cameraSessionActive || !arcoreActive || latestTrackingState != "TRACKING") {
            toast("Wait for active 4K session and ARCore TRACKING")
            return
        }
        val characteristics = cameraCharacteristics ?: return
        if (characteristics.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) != true ||
            characteristics.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) != true
        ) {
            toast("This camera cannot lock both AE and AWB")
            return
        }
        synchronized(stateLock) {
            lockingForRecording = true
            startingLockedRecording = false
            lockStableFrames = 0
            lastLockFrameNumber = -1L
        }
        try {
            setColorLocks(true)
            startStopButton.text = "CANCEL"
            messageText.text = "Message: locking exposure and white balance"
            mainHandler.postDelayed({ handleColorLockTimeout() }, COLOR_LOCK_TIMEOUT_MS)
        } catch (exc: Exception) {
            cancelPendingColorLock("Failed to request AE/AWB lock: ${exc.message}")
        }
    }

    private fun stopRecording() {
        var captureWriter: CaptureWriter? = null
        var wasLocking = false
        synchronized(stateLock) {
            if (lockingForRecording || startingLockedRecording) {
                lockingForRecording = false
                startingLockedRecording = false
                wasLocking = true
            } else if (recording) {
                recording = false
                captureWriter = writer
                writer = null
            } else {
                return
            }
        }
        if (wasLocking) {
            setColorLocks(false)
            mainHandler.post {
                startStopButton.text = "START 4K"
                messageText.text = "Message: color lock cancelled"
                updateUi()
            }
            return
        }
        val videoFrames = recorder?.endSegment() ?: 0
        captureWriter?.finish(SystemClock.elapsedRealtimeNanos(), videoFrames)
        setColorLocks(false)
        mainHandler.post {
            startStopButton.text = "START 4K"
            messageText.text = "Message: wrote PoseVideo dataset"
            updateUi()
        }
    }

    private fun setColorLocks(enabled: Boolean) {
        val builder = previewBuilder ?: throw IllegalStateException("Camera request is unavailable")
        builder.set(CaptureRequest.CONTROL_AE_LOCK, enabled)
        builder.set(CaptureRequest.CONTROL_AWB_LOCK, enabled)
        setRepeatingRequest()
    }

    private fun handleColorLockResult(result: TotalCaptureResult) {
        val shouldStart = synchronized(stateLock) {
            if (!lockingForRecording || result.frameNumber == lastLockFrameNumber) return@synchronized false
            lastLockFrameNumber = result.frameNumber
            val aeLocked = result.get(CaptureResult.CONTROL_AE_LOCK) == true
            val awbLocked = result.get(CaptureResult.CONTROL_AWB_LOCK) == true
            val aeState = result.get(CaptureResult.CONTROL_AE_STATE)
            val awbState = result.get(CaptureResult.CONTROL_AWB_STATE)
            val aeStable = aeState == CaptureResult.CONTROL_AE_STATE_CONVERGED ||
                aeState == CaptureResult.CONTROL_AE_STATE_LOCKED
            val awbStable = awbState == CaptureResult.CONTROL_AWB_STATE_CONVERGED ||
                awbState == CaptureResult.CONTROL_AWB_STATE_LOCKED
            val stable = aeLocked && awbLocked && aeStable && awbStable
            lockStableFrames = if (stable) lockStableFrames + 1 else 0
            if (lockStableFrames >= COLOR_LOCK_STABLE_FRAMES) {
                lockingForRecording = false
                startingLockedRecording = true
                true
            } else {
                false
            }
        }
        if (shouldStart) {
            val snapshot = cameraResultJson(result)
            mainHandler.post { beginLockedRecording(snapshot) }
        }
    }

    private fun beginLockedRecording(lockSnapshot: JSONObject) {
        val shouldBegin = synchronized(stateLock) {
            if (!startingLockedRecording) false else {
                startingLockedRecording = false
                true
            }
        }
        if (!shouldBegin) return
        if (latestTrackingState != "TRACKING") {
            cancelPendingColorLock("ARCore tracking was lost while locking color")
            return
        }
        val recorder = recorder ?: return
        val template = sessionTemplate ?: return
        val root = createOutputDir()
        val session = JSONObject(template.toString()).apply {
            put("capture_color_lock", lockSnapshot)
        }
        val captureWriter = CaptureWriter(root, session)
        try {
            recorder.beginSegment(root)
            captureWriter.start(SystemClock.elapsedRealtimeNanos())
            synchronized(stateLock) {
                writer = captureWriter
                recording = true
                outputPath = root.absolutePath
                poseCount = 0
                cameraFrameCount = 0
            }
            startStopButton.text = "STOP"
            outputText.text = "Output: ${root.absolutePath}"
            messageText.text = "Message: recording with AE/AWB locked"
        } catch (exc: Exception) {
            captureWriter.recordError(exc.message ?: exc.javaClass.simpleName)
            captureWriter.finish(SystemClock.elapsedRealtimeNanos())
            setColorLocks(false)
            toast("Failed to start recording: ${exc.message}")
        }
    }

    private fun handleColorLockTimeout() {
        val timedOut = synchronized(stateLock) {
            if (!lockingForRecording) false else {
                lockingForRecording = false
                true
            }
        }
        if (timedOut) cancelPendingColorLock("AE/AWB did not lock within 3 seconds")
    }

    private fun cancelPendingColorLock(message: String) {
        synchronized(stateLock) {
            lockingForRecording = false
            startingLockedRecording = false
        }
        try {
            setColorLocks(false)
        } catch (_: Exception) {
        }
        mainHandler.post {
            startStopButton.text = "START 4K"
            messageText.text = "Message: $message"
            updateUi()
        }
    }

    private fun onArcorePose(json: JSONObject) {
        val captureWriter = synchronized(stateLock) {
            if (!recording) null else writer
        } ?: return
        captureWriter.writePose(json)
        poseCount++
    }

    private fun cameraResultJson(result: TotalCaptureResult): JSONObject = JSONObject().apply {
        put("sensor_timestamp_ns", result.get(CaptureResult.SENSOR_TIMESTAMP))
        put("frame_number", result.frameNumber)
        putNullable("exposure_time_ns", result.get(CaptureResult.SENSOR_EXPOSURE_TIME))
        putNullable("sensitivity_iso", result.get(CaptureResult.SENSOR_SENSITIVITY))
        putNullable("focal_length_mm", result.get(CaptureResult.LENS_FOCAL_LENGTH))
        putRect("crop_region", result.get(CaptureResult.SCALER_CROP_REGION))
        putNullable("rolling_shutter_skew_ns", result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW))
        putNullable("ois_mode", result.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE))
        putNullable("eis_mode", result.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE))
        putNullable("af_state", result.get(CaptureResult.CONTROL_AF_STATE))
        putNullable("ae_state", result.get(CaptureResult.CONTROL_AE_STATE))
        putNullable("awb_state", result.get(CaptureResult.CONTROL_AWB_STATE))
        putNullable("ae_locked", result.get(CaptureResult.CONTROL_AE_LOCK))
        putNullable("awb_locked", result.get(CaptureResult.CONTROL_AWB_LOCK))
        putNullable("focus_distance_diopters", result.get(CaptureResult.LENS_FOCUS_DISTANCE))
        putNullable("tonemap_mode", result.get(CaptureResult.TONEMAP_MODE))
        putRggb("color_correction_gains", result.get(CaptureResult.COLOR_CORRECTION_GAINS))
        putColorTransform(
            "color_correction_transform",
            result.get(CaptureResult.COLOR_CORRECTION_TRANSFORM),
        )
    }

    private fun buildSessionJson(
        characteristics: CameraCharacteristics,
        config: CameraConfig,
    ): JSONObject = JSONObject().apply {
        put("format", "posevideo_session_v1")
        put("camera_id", config.cameraId)
        put("video", JSONObject().apply {
            put("width", VIDEO_WIDTH)
            put("height", VIDEO_HEIGHT)
            put("fps", VIDEO_FPS)
            put("bitrate", VIDEO_BITRATE)
            put("mime_type", VideoRecorder.MIME_TYPE)
        })
        put("arcore_config", JSONObject().apply {
            put("cpu_width", config.imageSize.width)
            put("cpu_height", config.imageSize.height)
            put("texture_width", config.textureSize.width)
            put("texture_height", config.textureSize.height)
            put("fps_min", config.fpsRange.lower)
            put("fps_max", config.fpsRange.upper)
        })
        put("sensor_orientation", characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION))
        putRect("active_array", characteristics.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE))
        putRect(
            "pre_correction_active_array",
            characteristics.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE),
        )
        putFloatArray(
            "intrinsic_calibration",
            characteristics.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION),
        )
        putFloatArray("lens_distortion", characteristics.get(CameraCharacteristics.LENS_DISTORTION))
        putFloatArray(
            "available_focal_lengths",
            characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS),
        )
        putIntArray(
            "available_ois_modes",
            characteristics.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION),
        )
        putIntArray(
            "available_eis_modes",
            characteristics.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES),
        )
        put("eis_requested", CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
        put("ois_requested", CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        put("ae_lock_available", characteristics.get(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE))
        put("awb_lock_available", characteristics.get(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE))
        put("photometric_policy", "require_stable_ae_awb_lock_before_recording")
    }

    private fun writeStartupFailure(message: String) {
        val root = createOutputDir("PoseVideo_error")
        root.mkdirs()
        File(root, "capture_report.json").writeText(JSONObject().apply {
            put("format", "posevideo_capture_report_v1")
            put("success", false)
            put("errors", JSONArray().put(message))
        }.toString(2))
    }

    private fun handleRuntimeFailure(prefix: String, exc: Exception) {
        val message = "$prefix: ${exc.message ?: exc.javaClass.simpleName}"
        val activeWriter = synchronized(stateLock) {
            writer?.also { it.recordError(message) }
        }
        if (activeWriter == null) writeStartupFailure(message)
        mainHandler.post {
            messageText.text = "Message: $message"
            startStopButton.isEnabled = false
        }
    }

    private fun closeCamera() {
        cameraSessionActive = false
        captureSession?.close()
        captureSession = null
        cameraDevice?.close()
        cameraDevice = null
        previewBuilder = null
    }

    private fun updateUi() {
        statusText.text =
            "Status: $latestTrackingState / Camera2 ${if (cameraSessionActive) "ACTIVE" else "WAITING"}"
        countsText.text = "ARCore poses: $poseCount / Camera2 frames: $cameraFrameCount"
        startStopButton.isEnabled = recording || lockingForRecording || startingLockedRecording ||
            (cameraSessionActive && arcoreActive && latestTrackingState == "TRACKING")
    }

    private fun startBackgroundThread() {
        if (backgroundThread != null) return
        backgroundThread = HandlerThread("posevideo-shared-camera").also { it.start() }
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

    private fun createOutputDir(prefix: String = "PoseVideo"): File {
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        return File(getExternalFilesDir(null) ?: filesDir, "${prefix}_$stamp")
    }

    private fun hasCameraPermission(): Boolean =
        checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    private fun toast(message: String) = Toast.makeText(this, message, Toast.LENGTH_LONG).show()

    private val cameraDeviceCallback = object : CameraDevice.StateCallback() {
        override fun onOpened(device: CameraDevice) {
            cameraDevice = device
            createCaptureSession()
        }

        override fun onClosed(device: CameraDevice) {
            cameraDevice = null
        }

        override fun onDisconnected(device: CameraDevice) {
            device.close()
            cameraDevice = null
        }

        override fun onError(device: CameraDevice, error: Int) {
            device.close()
            cameraDevice = null
            handleRuntimeFailure("CameraDevice error $error", IllegalStateException("camera error"))
        }
    }

    private val cameraSessionCallback = object : CameraCaptureSession.StateCallback() {
        override fun onConfigured(session: CameraCaptureSession) {
            captureSession = session
            setRepeatingRequest()
        }

        override fun onActive(session: CameraCaptureSession) {
            cameraSessionActive = true
            resumeArcore()
            mainHandler.post { updateUi() }
        }

        override fun onConfigureFailed(session: CameraCaptureSession) {
            cameraSessionActive = false
            handleRuntimeFailure(
                "ARCore + 4K Camera2 combination unsupported",
                IllegalStateException("capture session configure failed"),
            )
        }
    }

    private val cameraCaptureCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult,
        ) {
            handleColorLockResult(result)
            val captureWriter = synchronized(stateLock) {
                if (!recording) null else writer
            } ?: return
            captureWriter.writeCameraFrame(cameraResultJson(result))
            cameraFrameCount++
        }

        override fun onCaptureFailed(
            session: CameraCaptureSession,
            request: CaptureRequest,
            failure: CaptureFailure,
        ) {
            synchronized(stateLock) {
                writer?.recordError(
                    "Camera2 capture failed frame=${failure.frameNumber} reason=${failure.reason}"
                )
            }
        }
    }

    companion object {
        private const val CAMERA_PERMISSION_CODE = 43
        private const val VIDEO_WIDTH = 3840
        private const val VIDEO_HEIGHT = 2160
        private const val VIDEO_FPS = 30
        private const val VIDEO_BITRATE = 50_000_000
        private const val COLOR_LOCK_STABLE_FRAMES = 8
        private const val COLOR_LOCK_TIMEOUT_MS = 3_000L
    }
}

private fun JSONObject.putNullable(key: String, value: Any?) {
    if (value == null) put(key, JSONObject.NULL) else put(key, value)
}

private fun JSONObject.putRect(key: String, rect: Rect?) {
    if (rect == null) {
        put(key, JSONObject.NULL)
    } else {
        put(key, JSONArray(listOf(rect.left, rect.top, rect.right, rect.bottom)))
    }
}

private fun JSONObject.putFloatArray(key: String, values: FloatArray?) {
    if (values == null) put(key, JSONObject.NULL) else put(key, JSONArray(values.toList()))
}

private fun JSONObject.putIntArray(key: String, values: IntArray?) {
    if (values == null) put(key, JSONObject.NULL) else put(key, JSONArray(values.toList()))
}

private fun JSONObject.putRggb(key: String, value: RggbChannelVector?) {
    if (value == null) {
        put(key, JSONObject.NULL)
    } else {
        put(key, JSONArray(listOf(value.red, value.greenEven, value.greenOdd, value.blue)))
    }
}

private fun JSONObject.putColorTransform(key: String, value: ColorSpaceTransform?) {
    if (value == null) {
        put(key, JSONObject.NULL)
    } else {
        val elements = IntArray(18)
        value.copyElements(elements, 0)
        put(key, JSONArray(elements.toList()))
    }
}
