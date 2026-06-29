#!/usr/bin/env python3
"""Extract original stereo JPEG frames from a ROS1 bag.

This script writes sensor_msgs/CompressedImage.data directly to disk. It does
not decode, resize, undistort, or re-encode the images.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rosbags.highlevel import AnyReader


LEFT_TOPIC = "/camera/left/jpeg"
RIGHT_TOPIC = "/camera/right/jpeg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True, help="Input ROS1 bag")
    parser.add_argument("--output", type=Path, required=True, help="Output image directory")
    parser.add_argument("--left-topic", default=LEFT_TOPIC, help=f"Left image topic, default: {LEFT_TOPIC}")
    parser.add_argument("--right-topic", default=RIGHT_TOPIC, help=f"Right image topic, default: {RIGHT_TOPIC}")
    parser.add_argument("--force", action="store_true", help="Overwrite existing extracted images")
    return parser.parse_args()


def stamp_to_ns(stamp: Any) -> int:
    nsec = getattr(stamp, "nanosec", getattr(stamp, "nsec", 0))
    return int(stamp.sec) * 1_000_000_000 + int(nsec)


def message_timestamp_ns(msg: Any, receive_timestamp: int) -> int:
    try:
        return stamp_to_ns(msg.header.stamp)
    except AttributeError:
        return int(receive_timestamp)


def clean_output_dir(path: Path, force: bool) -> None:
    if not path.exists():
        path.mkdir(parents=True)
        return
    if not force:
        raise SystemExit(f"{path} exists; pass --force to overwrite extracted images")
    for child in path.iterdir():
        if child.is_file() or child.is_symlink():
            child.unlink()
        elif child.is_dir():
            clean_output_dir(child, True)
            child.rmdir()


def write_frame(out_dir: Path, index: int, timestamp_ns: int, data: bytes) -> str:
    timestamp_sec = timestamp_ns / 1_000_000_000
    filename = f"{index:06d}_{timestamp_sec:.9f}.jpg"
    (out_dir / filename).write_bytes(data)
    return filename


def main() -> None:
    args = parse_args()
    if not args.bag.exists():
        raise SystemExit(f"missing bag: {args.bag}")

    left_dir = args.output / "left"
    right_dir = args.output / "right"
    clean_output_dir(left_dir, args.force)
    clean_output_dir(right_dir, args.force)

    topic_to_side = {
        args.left_topic: ("left", left_dir),
        args.right_topic: ("right", right_dir),
    }
    counts = {"left": 0, "right": 0}
    first_timestamp_ns: dict[str, int | None] = {"left": None, "right": None}
    last_timestamp_ns: dict[str, int | None] = {"left": None, "right": None}
    samples: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}

    with AnyReader([args.bag]) as reader:
        selected = [conn for conn in reader.connections if conn.topic in topic_to_side]
        if not selected:
            available = "\n".join(conn.topic for conn in reader.connections)
            raise SystemExit(
                f"no matching image topics found: {args.left_topic}, {args.right_topic}\n"
                f"available topics:\n{available}"
            )

        for conn, timestamp, rawdata in reader.messages(connections=selected):
            side, out_dir = topic_to_side[conn.topic]
            msg = reader.deserialize(rawdata, conn.msgtype)
            image_data = bytes(msg.data)
            if not image_data:
                continue
            timestamp_ns = message_timestamp_ns(msg, timestamp)
            index = counts[side]
            filename = write_frame(out_dir, index, timestamp_ns, image_data)
            counts[side] += 1
            if first_timestamp_ns[side] is None:
                first_timestamp_ns[side] = timestamp_ns
            last_timestamp_ns[side] = timestamp_ns
            if len(samples[side]) < 5:
                samples[side].append(
                    {
                        "file": f"{side}/{filename}",
                        "timestamp_sec": timestamp_ns / 1_000_000_000,
                        "bytes": len(image_data),
                        "format": getattr(msg, "format", ""),
                    }
                )

    manifest = {
        "bag": str(args.bag),
        "output": str(args.output),
        "topics": {"left": args.left_topic, "right": args.right_topic},
        "counts": counts,
        "first_timestamp_sec": {
            key: (value / 1_000_000_000 if value is not None else None)
            for key, value in first_timestamp_ns.items()
        },
        "last_timestamp_sec": {
            key: (value / 1_000_000_000 if value is not None else None)
            for key, value in last_timestamp_ns.items()
        },
        "samples": samples,
        "notes": "Images are raw CompressedImage.data bytes; no decode, resize, undistort, or re-encode.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
