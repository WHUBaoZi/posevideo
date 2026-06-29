# PoseFrame

Small Android/ARCore prototype for capturing synchronized phone images and
ARCore VIO poses. The app selects the highest-resolution CPU image stream
advertised by ARCore and saves keyframes directly from the same ARCore Frame as
the pose and intrinsics.

It writes a Nerfstudio-style dataset:

```text
PoseFrame_YYYYMMDD_HHMMSS/
  images/frame_000001.jpg
  transforms.json
  metadata.json
  capture_report.json
```

## Build

On this workstation:

```bash
cd /home/baobaozi/metacam/android/poseframe
export ANDROID_HOME="$HOME/Android/Sdk"
export ANDROID_SDK_ROOT="$ANDROID_HOME"
"$HOME/.local/gradle/gradle-8.10.2/bin/gradle" assembleDebug
```

The debug APK is written to:

```text
app/build/outputs/apk/debug/app-debug.apk
```

The project can also be opened directly in Android Studio.

## Usage

1. Install on an ARCore-supported Android phone.
2. Grant camera permission.
3. Wait until status is `TRACKING`.
4. Use the default `Auto keyframe` mode, or select 1fps/2fps/5fps for manual tests.
5. Tap `START`.
6. Move slowly with enough overlap; the app skips frames when pose matching or motion quality is poor.
7. Tap `STOP` to write `transforms.json`, `metadata.json`, and `capture_report.json`.

The app shows the selected ARCore CPU image, GPU texture, and FPS configuration.
The output path is shown on screen. Copy the generated directory to the workstation and train with
Nerfstudio, for example:

```bash
ns-train splatfacto --data /path/to/PoseFrame_YYYYMMDD_HHMMSS
```

Before training, verify that the phone actually produced high-resolution JPEGs:

```bash
python3 /home/baobaozi/metacam/scripts/metacam/check_capture_dataset.py \
  /path/to/PoseFrame_YYYYMMDD_HHMMSS
```

The checker also verifies that ARCore poses keep updating for the whole capture,
that synchronized image/pose timestamps agree, and prints selected camera
configuration, saved-frame motion, and skip reasons.
If it reports repeated pose timestamps, reinstall the latest APK and try again;
the app skips saving frames whenever the latest ARCore pose is stale or cannot
be matched tightly to the high-resolution JPEG timestamp.

## Notes

- `transforms.json` stores one camera-to-world matrix per saved JPEG.
- `metadata.json` stores synchronized ARCore image/pose timestamps, exact CPU
  image intrinsics, and saved-frame motion.
- `capture_report.json` summarizes saved frames, skipped frames, pose/image
  timing, adjacent keyframe motion, all supported CameraConfigs, and the selected
  CPU/GPU/FPS configuration.
- Resolution is limited to the highest synchronized CPU image stream exposed by
  the phone's ARCore implementation; the app no longer issues 12MP still captures.
