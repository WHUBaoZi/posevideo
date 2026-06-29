#!/usr/bin/env python3
"""Build a FAST-LIVO-style camera.bag from FAST-LIO odometry.

The downstream MetaCam COLMAP preparation scripts expect a bag with
``image0_odom`` and ``image1_odom`` topics whose poses are camera-to-world
poses. FAST-LIO normally publishes a LiDAR pose only, so this script applies
the dataset calibration to synthesize left/right camera poses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.rosbag1 import Writer
from rosbags.typesys import Stores, get_typestore


def normalize_quat_xyzw(q: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(q))
    if norm == 0.0:
        raise ValueError("zero-length quaternion")
    return q / norm


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = normalize_quat_xyzw(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    rxx, ryx, rzx, rxy, ryy, rzy, rxz, ryz, rzz = rot.flat
    k = (
        np.array(
            [
                [rxx - ryy - rzz, 0.0, 0.0, 0.0],
                [ryx + rxy, ryy - rxx - rzz, 0.0, 0.0],
                [rzx + rxz, rzy + ryz, rzz - rxx - ryy, 0.0],
                [ryz - rzy, rzx - rxz, rxy - ryx, rxx + ryy + rzz],
            ],
            dtype=np.float64,
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(k)
    q_wxyz = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if q_wxyz[0] < 0.0:
        q_wxyz *= -1.0
    return normalize_quat_xyzw(np.array([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]], dtype=np.float64))


def stamp_to_ns(stamp: Any) -> int:
    nsec = getattr(stamp, "nanosec", getattr(stamp, "nsec", 0))
    return int(stamp.sec) * 1_000_000_000 + int(nsec)


def ns_to_time(ns: int, Time: type) -> Any:
    return Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def pose_to_matrix(pose: Any) -> np.ndarray:
    rot = quat_xyzw_to_rotmat(
        np.array(
            [
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ],
            dtype=np.float64,
        )
    )
    trans = np.array([pose.position.x, pose.position.y, pose.position.z], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    return mat


def transform_from_json(camera: dict[str, Any], direction: str) -> np.ndarray:
    transform = camera["transform_from_lidar"]
    rot = np.array(transform["rotation"], dtype=np.float64)
    trans = np.array(transform["position"], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    if direction == "camera_from_lidar":
        return mat
    if direction == "lidar_from_camera":
        return np.linalg.inv(mat)
    raise ValueError(f"unknown extrinsic direction: {direction}")


def odom_msg(
    *,
    typestore: Any,
    stamp_ns: int,
    seq: int,
    frame_id: str,
    child_frame_id: str,
    pose_c2w: np.ndarray,
    source_msg: Any | None = None,
) -> Any:
    Time = typestore.types["builtin_interfaces/msg/Time"]
    Header = typestore.types["std_msgs/msg/Header"]
    Point = typestore.types["geometry_msgs/msg/Point"]
    Quaternion = typestore.types["geometry_msgs/msg/Quaternion"]
    Pose = typestore.types["geometry_msgs/msg/Pose"]
    PoseWithCovariance = typestore.types["geometry_msgs/msg/PoseWithCovariance"]
    Vector3 = typestore.types["geometry_msgs/msg/Vector3"]
    Twist = typestore.types["geometry_msgs/msg/Twist"]
    TwistWithCovariance = typestore.types["geometry_msgs/msg/TwistWithCovariance"]
    Odometry = typestore.types["nav_msgs/msg/Odometry"]

    rot = pose_c2w[:3, :3]
    trans = pose_c2w[:3, 3]
    quat = rotmat_to_quat_xyzw(rot)

    pose_cov = np.zeros(36, dtype=np.float64)
    twist_cov = np.zeros(36, dtype=np.float64)
    linear = Vector3(x=0.0, y=0.0, z=0.0)
    angular = Vector3(x=0.0, y=0.0, z=0.0)
    if source_msg is not None:
        try:
            pose_cov = np.array(source_msg.pose.covariance, dtype=np.float64)
            twist_cov = np.array(source_msg.twist.covariance, dtype=np.float64)
            linear = source_msg.twist.twist.linear
            angular = source_msg.twist.twist.angular
        except AttributeError:
            pass

    return Odometry(
        header=Header(seq=seq, stamp=ns_to_time(stamp_ns, Time), frame_id=frame_id),
        child_frame_id=child_frame_id,
        pose=PoseWithCovariance(
            pose=Pose(
                position=Point(x=float(trans[0]), y=float(trans[1]), z=float(trans[2])),
                orientation=Quaternion(x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3])),
            ),
            covariance=pose_cov,
        ),
        twist=TwistWithCovariance(twist=Twist(linear=linear, angular=angular), covariance=twist_cov),
    )


def load_calibration_transforms(calibration_path: Path, direction: str) -> tuple[dict[str, np.ndarray], np.ndarray]:
    data = json.loads(calibration_path.read_text())
    cameras = {camera["name"]: camera for camera in data["cameras"]}
    missing = {"left", "right"} - set(cameras)
    if missing:
        raise RuntimeError(f"calibration missing cameras: {sorted(missing)}")
    t_lidar_imu = np.eye(4, dtype=np.float64)
    imu_items = data.get("imu", [])
    if imu_items:
        transform = imu_items[0].get("lidar_to_imu_transform", {})
        if transform:
            t_lidar_imu[:3, :3] = np.array(transform.get("rotation", np.eye(3)), dtype=np.float64)
            t_lidar_imu[:3, 3] = np.array(transform.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
    return {
        "left": transform_from_json(cameras["left"], direction),
        "right": transform_from_json(cameras["right"], direction),
    }, t_lidar_imu


def build_camera_bag(args: argparse.Namespace) -> None:
    if args.output.exists():
        if not args.force:
            raise SystemExit(f"{args.output} already exists; pass --force to overwrite")
        args.output.unlink()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    typestore = get_typestore(Stores.ROS1_NOETIC)
    topic_names = {
        "left": args.left_topic,
        "right": args.right_topic,
        "lidar": args.lidar_topic,
    }
    t_cam_lidar, t_lidar_imu = load_calibration_transforms(args.calibration, args.extrinsic_direction)
    t_body_lidar = t_lidar_imu if args.apply_lidar_to_imu_offset else np.eye(4, dtype=np.float64)

    count = 0
    with AnyReader([args.odom_bag]) as reader, Writer(args.output) as writer:
        connections_in = [conn for conn in reader.connections if conn.topic == args.odom_topic]
        if not connections_in:
            topics = ", ".join(sorted({conn.topic for conn in reader.connections}))
            raise RuntimeError(f"topic {args.odom_topic!r} not found in {args.odom_bag}; topics: {topics}")

        connections_out = {
            key: writer.add_connection(topic, "nav_msgs/msg/Odometry", typestore=typestore)
            for key, topic in topic_names.items()
        }
        for connection, timestamp, rawdata in reader.messages(connections=connections_in):
            msg = reader.deserialize(rawdata, connection.msgtype)
            stamp_ns = stamp_to_ns(msg.header.stamp) if getattr(msg, "header", None) else timestamp
            t_world_lidar = pose_to_matrix(msg.pose.pose)

            out_messages = {
                "lidar": odom_msg(
                    typestore=typestore,
                    stamp_ns=stamp_ns,
                    seq=count,
                    frame_id=args.frame_id,
                    child_frame_id=args.lidar_frame,
                    pose_c2w=t_world_lidar,
                    source_msg=msg,
                ),
                "left": odom_msg(
                    typestore=typestore,
                    stamp_ns=stamp_ns,
                    seq=count,
                    frame_id=args.frame_id,
                    child_frame_id=args.left_frame,
                    pose_c2w=t_world_lidar @ t_body_lidar @ np.linalg.inv(t_cam_lidar["left"]),
                    source_msg=msg,
                ),
                "right": odom_msg(
                    typestore=typestore,
                    stamp_ns=stamp_ns,
                    seq=count,
                    frame_id=args.frame_id,
                    child_frame_id=args.right_frame,
                    pose_c2w=t_world_lidar @ t_body_lidar @ np.linalg.inv(t_cam_lidar["right"]),
                    source_msg=msg,
                ),
            }
            for key, out_msg in out_messages.items():
                writer.write(connections_out[key], stamp_ns, typestore.serialize_ros1(out_msg, out_msg.__msgtype__))
            count += 1

    report = {
        "input_odom_bag": str(args.odom_bag),
        "input_odom_topic": args.odom_topic,
        "output_camera_bag": str(args.output),
        "messages_per_topic": count,
        "extrinsic_direction": args.extrinsic_direction,
        "apply_lidar_to_imu_offset": args.apply_lidar_to_imu_offset,
        "topics": topic_names,
    }
    report_path = args.output.with_suffix(".summary.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--odom-bag", type=Path, required=True, help="ROS1 bag containing FAST-LIO odometry")
    parser.add_argument("--odom-topic", default="/Odometry", help="LiDAR odometry topic in --odom-bag")
    parser.add_argument("--calibration", type=Path, required=True, help="MetaCam calibration.json")
    parser.add_argument("--output", type=Path, required=True, help="Output camera.bag")
    parser.add_argument(
        "--extrinsic-direction",
        choices=["camera_from_lidar", "lidar_from_camera"],
        default="camera_from_lidar",
        help="Meaning of calibration cameras[*].transform_from_lidar. Default matches the JSON key.",
    )
    parser.add_argument(
        "--no-lidar-to-imu-offset",
        dest="apply_lidar_to_imu_offset",
        action="store_false",
        help="Do not compose calibration imu[0].lidar_to_imu_transform before camera extrinsics.",
    )
    parser.set_defaults(apply_lidar_to_imu_offset=True)
    parser.add_argument("--left-topic", default="image0_odom")
    parser.add_argument("--right-topic", default="image1_odom")
    parser.add_argument("--lidar-topic", default="lidar_odom")
    parser.add_argument("--frame-id", default="map")
    parser.add_argument("--lidar-frame", default="lidar")
    parser.add_argument("--left-frame", default="camera_left")
    parser.add_argument("--right-frame", default="camera_right")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    build_camera_bag(parse_args())
