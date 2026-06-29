#!/usr/bin/env python3
"""Convert a binary PCD point cloud to a simple colored binary PLY."""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np


def parse_header(path: Path) -> tuple[dict[str, list[str]], int]:
    header: dict[str, list[str]] = {}
    offset = 0
    with path.open("rb") as file:
        while True:
            line = file.readline()
            if not line:
                raise ValueError(f"PCD header ended before DATA line: {path}")
            offset += len(line)
            text = line.decode("utf-8", errors="replace").strip()
            if not text or text.startswith("#"):
                continue
            parts = text.split()
            header[parts[0].upper()] = parts[1:]
            if parts[0].upper() == "DATA":
                break
    return header, offset


def pcd_dtype(header: dict[str, list[str]]) -> np.dtype:
    fields = header.get("FIELDS")
    sizes = [int(item) for item in header.get("SIZE", [])]
    types = header.get("TYPE", [])
    counts = [int(item) for item in header.get("COUNT", ["1"] * len(fields or []))]
    if not fields or len(fields) != len(sizes) or len(fields) != len(types) or len(fields) != len(counts):
        raise ValueError("PCD header has inconsistent FIELDS/SIZE/TYPE/COUNT")

    numpy_fields = []
    for name, size, kind, count in zip(fields, sizes, types, counts):
        key = (kind.upper(), size)
        if key == ("F", 4):
            dtype = "<f4"
        elif key == ("F", 8):
            dtype = "<f8"
        elif key == ("I", 1):
            dtype = "i1"
        elif key == ("I", 2):
            dtype = "<i2"
        elif key == ("I", 4):
            dtype = "<i4"
        elif key == ("U", 1):
            dtype = "u1"
        elif key == ("U", 2):
            dtype = "<u2"
        elif key == ("U", 4):
            dtype = "<u4"
        else:
            raise ValueError(f"Unsupported PCD field type: {name} TYPE={kind} SIZE={size}")
        if count == 1:
            numpy_fields.append((name, dtype))
        else:
            numpy_fields.append((name, dtype, (count,)))
    return np.dtype(numpy_fields)


def point_count(header: dict[str, list[str]]) -> int:
    if "POINTS" in header:
        return int(header["POINTS"][0])
    width = int(header.get("WIDTH", ["0"])[0])
    height = int(header.get("HEIGHT", ["1"])[0])
    count = width * height
    if count <= 0:
        raise ValueError("PCD header is missing POINTS and has invalid WIDTH/HEIGHT")
    return count


def decode_rgb(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    color_field = "rgb" if "rgb" in points.dtype.names else "rgba" if "rgba" in points.dtype.names else None
    if color_field is None:
        n = len(points)
        return (np.full(n, 255, dtype=np.uint8),) * 3

    raw = points[color_field]
    if raw.dtype.kind == "f":
        packed = raw.astype("<f4", copy=False).view("<u4")
    else:
        packed = raw.astype("<u4", copy=False)
    red = ((packed >> 16) & 255).astype(np.uint8)
    green = ((packed >> 8) & 255).astype(np.uint8)
    blue = (packed & 255).astype(np.uint8)
    return red, green, blue


def read_pcd(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    header, offset = parse_header(path)
    data_mode = header.get("DATA", [""])[0].lower()
    if data_mode != "binary":
        raise ValueError(f"Only DATA binary PCD is supported, got DATA {data_mode!r}")

    dtype = pcd_dtype(header)
    count = point_count(header)
    with path.open("rb") as file:
        file.seek(offset)
        points = np.frombuffer(file.read(dtype.itemsize * count), dtype=dtype, count=count)
    for required in ("x", "y", "z"):
        if required not in points.dtype.names:
            raise ValueError(f"PCD is missing required field {required!r}")

    x = points["x"].astype(np.float32, copy=False)
    y = points["y"].astype(np.float32, copy=False)
    z = points["z"].astype(np.float32, copy=False)
    red, green, blue = decode_rgb(points)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    return x[finite], y[finite], z[finite], np.stack([red[finite], green[finite], blue[finite]], axis=1)


def write_ply(path: Path, x: np.ndarray, y: np.ndarray, z: np.ndarray, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(x)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertices = np.empty(len(x), dtype=dtype)
    vertices["x"] = x
    vertices["y"] = y
    vertices["z"] = z
    vertices["red"] = rgb[:, 0]
    vertices["green"] = rgb[:, 1]
    vertices["blue"] = rgb[:, 2]
    with path.open("wb") as file:
        file.write(header)
        file.write(vertices.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    x, y, z, rgb = read_pcd(args.input)
    write_ply(args.output, x, y, z, rgb)
    print(f"converted {len(x)} points: {args.input} -> {args.output}")


if __name__ == "__main__":
    main()
