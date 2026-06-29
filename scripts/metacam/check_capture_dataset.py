#!/usr/bin/env python3
import argparse
import json
import statistics
from pathlib import Path

from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a PoseFrame/PoseVideo Nerfstudio dataset.")
    parser.add_argument("dataset", type=Path, help="prepared phone capture directory")
    parser.add_argument("--min-width", type=int, default=1280)
    parser.add_argument("--min-height", type=int, default=720)
    args = parser.parse_args()

    root = args.dataset
    images_dir = root / "images"
    transforms_path = root / "transforms.json"
    metadata_path = root / "metadata.json"
    report_path = root / "capture_report.json"

    errors = []
    if not images_dir.is_dir():
        errors.append(f"missing images dir: {images_dir}")
    if not transforms_path.is_file():
        errors.append(f"missing transforms.json: {transforms_path}")
    if not metadata_path.is_file():
        errors.append(f"missing metadata.json: {metadata_path}")
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 2

    image_paths = sorted(images_dir.glob("*.jpg"))
    transforms = json.loads(transforms_path.read_text())
    metadata = json.loads(metadata_path.read_text())
    report = json.loads(report_path.read_text()) if report_path.is_file() else {}
    frames = transforms.get("frames", [])
    meta_frames = metadata.get("frames", [])
    warnings = []

    sizes = {}
    for path in image_paths:
        with Image.open(path) as img:
            sizes[img.size] = sizes.get(img.size, 0) + 1

    print(f"dataset: {root}")
    print(f"images: {len(image_paths)}")
    print(f"transforms frames: {len(frames)}")
    print(f"metadata frames: {len(meta_frames)}")
    print(f"transforms camera: {transforms.get('w')}x{transforms.get('h')} "
          f"fx={transforms.get('fl_x')} fy={transforms.get('fl_y')}")
    print("image sizes:")
    for (width, height), count in sorted(sizes.items(), key=lambda item: (-item[0][0] * item[0][1], item[0])):
        flag = "HIGHRES" if width >= args.min_width and height >= args.min_height else "LOWRES"
        print(f"  {width}x{height}: {count} [{flag}]")

    if meta_frames:
        first = meta_frames[0]
        keys = [
            "image_source",
            "image_timestamp_ns",
            "arcore_timestamp_ns",
            "arcore_width",
            "arcore_height",
            "arcore_fl_x",
            "arcore_fl_y",
        ]
        print("metadata sample:")
        print(f"  image_source={metadata.get('image_source')}")
        for key in keys[1:]:
            print(f"  {key}={first.get(key)}")

        arcore_times = [frame.get("arcore_timestamp_ns") for frame in meta_frames]
        arcore_times = [value for value in arcore_times if isinstance(value, int)]
        if arcore_times:
            unique_arcore_times = len(set(arcore_times))
            arcore_duration = (max(arcore_times) - min(arcore_times)) / 1e9
            print(f"arcore pose timestamps: unique={unique_arcore_times} duration={arcore_duration:.3f}s")
        image_times = [frame.get("image_timestamp_ns") for frame in meta_frames]
        image_times = [value for value in image_times if isinstance(value, int)]
        if len(image_times) >= 2:
            image_duration = (max(image_times) - min(image_times)) / 1e9
            print(f"image timestamps: duration={image_duration:.3f}s")
        pose_match_deltas = [
            abs(frame.get("pose_match_delta_ns")) / 1e6
            for frame in meta_frames
            if isinstance(frame.get("pose_match_delta_ns"), int)
        ]
        if pose_match_deltas:
            print(
                "pose/image match delta ms: "
                f"median={statistics.median(pose_match_deltas):.1f} "
                f"max={max(pose_match_deltas):.1f}"
            )
        translations = [
            frame.get("delta_translation_m")
            for frame in meta_frames
            if isinstance(frame.get("delta_translation_m"), (int, float))
        ]
        rotations = [
            frame.get("delta_rotation_deg")
            for frame in meta_frames
            if isinstance(frame.get("delta_rotation_deg"), (int, float))
        ]
        if translations:
            print(
                "saved-frame motion: "
                f"translation median={statistics.median(translations):.3f}m max={max(translations):.3f}m"
            )
        if rotations:
            print(
                "saved-frame motion: "
                f"rotation median={statistics.median(rotations):.2f}deg max={max(rotations):.2f}deg"
            )

    if report:
        print("capture report:")
        print(f"  frame_count={report.get('frame_count')}")
        print(f"  skipped_count={report.get('skipped_count')}")
        selected_config = report.get("selected_camera_config") or {}
        if selected_config:
            print(
                "  selected CPU/GPU/FPS="
                f"{selected_config.get('cpu_width')}x{selected_config.get('cpu_height')} / "
                f"{selected_config.get('texture_width')}x{selected_config.get('texture_height')} / "
                f"{selected_config.get('fps_min')}-{selected_config.get('fps_max')}"
            )
        skip_counts = report.get("skip_counts") or {}
        if skip_counts:
            print("  skip_counts:")
            for reason, count in sorted(skip_counts.items()):
                print(f"    {reason}: {count}")

    if frames:
        transforms = [
            tuple(round(value, 6) for row in frame.get("transform_matrix", []) for value in row)
            for frame in frames
        ]
        unique_transforms = len(set(transforms))
        print(f"unique transforms rounded: {unique_transforms}")

    ok = True
    if len(image_paths) < 30:
        warnings.append("low saved frame count; COLMAP/3DGS may be weak")
    if len(image_paths) != len(frames) or len(image_paths) != len(meta_frames):
        print("ERROR: image/transforms/metadata frame counts do not match")
        ok = False
    if not sizes:
        print("ERROR: no jpg images found")
        ok = False
    if sizes and max(width for width, _ in sizes) < args.min_width:
        print(f"ERROR: max image width is below {args.min_width}")
        ok = False
    if sizes and max(height for _, height in sizes) < args.min_height:
        print(f"ERROR: max image height is below {args.min_height}")
        ok = False
    image_source = metadata.get("image_source")
    valid_sources = {
        "camera2_jpeg_with_arcore_pose",
        "arcore_highres_cpu_image",
        "posevideo_camera2_4k",
    }
    if image_source not in valid_sources:
        print(f"ERROR: unsupported metadata image_source: {image_source}")
        ok = False
    if meta_frames and "image_timestamp_ns" not in meta_frames[0]:
        print("ERROR: metadata frames lack image_timestamp_ns")
        ok = False
    if meta_frames:
        arcore_times = [frame.get("arcore_timestamp_ns") for frame in meta_frames]
        arcore_times = [value for value in arcore_times if isinstance(value, int)]
        image_times = [frame.get("image_timestamp_ns") for frame in meta_frames]
        image_times = [value for value in image_times if isinstance(value, int)]
        if arcore_times and len(set(arcore_times)) < max(2, len(meta_frames) // 2):
            print("ERROR: too few unique ARCore pose timestamps; pose likely stopped updating")
            ok = False
        if len(arcore_times) >= 2 and len(image_times) >= 2:
            arcore_duration = (max(arcore_times) - min(arcore_times)) / 1e9
            image_duration = (max(image_times) - min(image_times)) / 1e9
            if image_duration > 0 and arcore_duration < image_duration * 0.5:
                print("ERROR: ARCore pose timestamp span is much shorter than image timestamp span")
                ok = False
        pose_match_deltas = [
            abs(frame.get("pose_match_delta_ns")) / 1e6
            for frame in meta_frames
            if isinstance(frame.get("pose_match_delta_ns"), int)
        ]
        if pose_match_deltas:
            if image_source in {"arcore_highres_cpu_image", "posevideo_camera2_4k"}:
                if max(pose_match_deltas) > 5.0:
                    print("ERROR: synchronized ARCore image/pose delta exceeds 5ms")
                    ok = False
            else:
                if max(pose_match_deltas) > 250.0:
                    print("ERROR: pose/image match delta exceeds 250ms")
                    ok = False
                elif statistics.median(pose_match_deltas) > 80.0:
                    warnings.append("median pose/image match delta exceeds 80ms")
        translations = [
            frame.get("delta_translation_m")
            for frame in meta_frames
            if isinstance(frame.get("delta_translation_m"), (int, float))
        ]
        rotations = [
            frame.get("delta_rotation_deg")
            for frame in meta_frames
            if isinstance(frame.get("delta_rotation_deg"), (int, float))
        ]
        if translations and max(translations) > 0.35:
            warnings.append("saved adjacent translation exceeds 0.35m")
        if rotations and max(rotations) > 18.0:
            warnings.append("saved adjacent rotation exceeds 18deg")
    if frames:
        transforms = [
            tuple(round(value, 6) for row in frame.get("transform_matrix", []) for value in row)
            for frame in frames
        ]
        if len(set(transforms)) < max(2, len(frames) // 2):
            print("ERROR: too few unique transform matrices; pose likely repeated")
            ok = False

    if image_source == "arcore_highres_cpu_image":
        if not report_path.is_file():
            print("ERROR: synchronized capture is missing capture_report.json")
            ok = False
        selected = report.get("selected_camera_config") or {}
        if not selected:
            print("ERROR: synchronized capture report lacks selected_camera_config")
            ok = False
        elif selected.get("cpu_width", 0) <= 640 and selected.get("cpu_height", 0) <= 480:
            warnings.append("device only supplied a 640x480 synchronized CPU stream")
    elif image_source == "posevideo_camera2_4k":
        extraction_report = root / "extraction_report.json"
        if not extraction_report.is_file():
            print("ERROR: prepared PoseVideo dataset lacks extraction_report.json")
            ok = False
        if sizes and set(sizes) != {(3840, 2160)}:
            print("ERROR: prepared PoseVideo images are not all 3840x2160")
            ok = False

    for warning in warnings:
        print(f"WARNING: {warning}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
