# PoseVideo

Experimental Android capture app that runs ARCore VIO and a Camera2
`3840x2160@30fps` H.264 stream in one SharedCamera capture session.
It follows the camera/session ordering used by Google's official
`shared_camera_java` sample, with one additional MediaCodec surface.

The app is intentionally strict: if the phone cannot configure the exact 4K
stream alongside ARCore, capture stops and writes an error report.

Before each recording, PoseVideo waits for Camera2 auto exposure and white
balance to settle, locks both for eight consecutive frames, and only then
starts the MP4 segment. A lock timeout cancels capture instead of writing a
photometrically inconsistent dataset. Camera metadata records the lock state,
ISO/exposure, white-balance gains, color transform, focus distance, and tone-map
mode for every frame.

```text
PoseVideo_YYYYMMDD_HHMMSS/
  video/camera2_4k.mp4
  arcore_poses.jsonl
  camera_frames.jsonl
  video_frames.jsonl
  session.json
  capture_report.json
```

Build:

```bash
cd /home/baobaozi/metacam/android/posevideo
export ANDROID_HOME="$HOME/Android/Sdk"
export ANDROID_SDK_ROOT="$ANDROID_HOME"
"$HOME/.local/gradle/gradle-8.10.2/bin/gradle" assembleDebug
```

APK:

```text
app/build/outputs/apk/debug/app-debug.apk
```

After copying a capture to the workstation:

```bash
FORCE=1 scripts/run_posevideo_prepare.sh /path/to/PoseVideo_YYYYMMDD_HHMMSS
FORCE=1 scripts/run_arcore_colmap.sh \
  /path/to/PoseVideo_YYYYMMDD_HHMMSS/outputs/posevideo_dataset
```

The preparation step associates MediaCodec PTS with Camera2
`SENSOR_TIMESTAMP`, interpolates ARCore poses with translation interpolation
and rotation SLERP, then selects motion-aware sharp keyframes. PoseVideo does
not silently fall back to a lower video resolution: an unsupported 4K shared
session is reported as an error.
