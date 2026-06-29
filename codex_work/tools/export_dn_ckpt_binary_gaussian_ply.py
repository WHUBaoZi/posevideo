#!/usr/bin/env python3
"""Export a DN-Splatter checkpoint to binary_little_endian Gaussian PLY."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_dataparser_transform(path: Path) -> tuple[float, np.ndarray]:
    obj = load_json(path)
    scale = float(obj["scale"])
    transform = np.asarray(obj["transform"], dtype=np.float64)
    if transform.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :] = transform
        transform = out
    if transform.shape != (4, 4):
        raise ValueError(f"Unexpected dataparser transform shape {transform.shape}")
    return scale, transform


def load_applied_transform(path: Path) -> np.ndarray | None:
    obj = load_json(path)
    if "applied_transform" not in obj:
        return None
    transform = np.asarray(obj["applied_transform"], dtype=np.float64)
    if transform.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :] = transform
        return out
    if transform.shape == (4, 4):
        return transform
    raise ValueError(f"Unexpected applied_transform shape {transform.shape}")


def matrix_to_quaternion(rotation_matrix: torch.Tensor) -> torch.Tensor:
    trace = torch.trace(rotation_matrix)
    if trace > 0:
        s = torch.sqrt(trace + 1.0) * 2.0
        quat = torch.stack(
            (
                0.25 * s,
                (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / s,
                (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / s,
                (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / s,
            )
        )
    else:
        diag = torch.diag(rotation_matrix)
        i = int(torch.argmax(diag).item())
        if i == 0:
            s = torch.sqrt(1.0 + rotation_matrix[0, 0] - rotation_matrix[1, 1] - rotation_matrix[2, 2]) * 2.0
            quat = torch.stack(
                (
                    (rotation_matrix[2, 1] - rotation_matrix[1, 2]) / s,
                    0.25 * s,
                    (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / s,
                    (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / s,
                )
            )
        elif i == 1:
            s = torch.sqrt(1.0 + rotation_matrix[1, 1] - rotation_matrix[0, 0] - rotation_matrix[2, 2]) * 2.0
            quat = torch.stack(
                (
                    (rotation_matrix[0, 2] - rotation_matrix[2, 0]) / s,
                    (rotation_matrix[0, 1] + rotation_matrix[1, 0]) / s,
                    0.25 * s,
                    (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / s,
                )
            )
        else:
            s = torch.sqrt(1.0 + rotation_matrix[2, 2] - rotation_matrix[0, 0] - rotation_matrix[1, 1]) * 2.0
            quat = torch.stack(
                (
                    (rotation_matrix[1, 0] - rotation_matrix[0, 1]) / s,
                    (rotation_matrix[0, 2] + rotation_matrix[2, 0]) / s,
                    (rotation_matrix[1, 2] + rotation_matrix[2, 1]) / s,
                    0.25 * s,
                )
            )
    return torch.nn.functional.normalize(quat, dim=-1)


def quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = torch.unbind(q1, dim=-1)
    w2, x2, y2, z2 = torch.unbind(q2, dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def transform_to_dataset_frame(
    means: torch.Tensor,
    scales: torch.Tensor,
    quats: torch.Tensor,
    normals: torch.Tensor,
    dataparser_scale: float,
    dataparser_transform: np.ndarray,
    applied_transform: np.ndarray | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if applied_transform is not None:
        saved_to_internal = dataparser_transform @ np.linalg.inv(applied_transform)
    else:
        saved_to_internal = dataparser_transform
    internal_to_saved = np.linalg.inv(saved_to_internal)
    rotation = torch.tensor(internal_to_saved[:3, :3].tolist(), dtype=torch.float32)
    translation = torch.tensor(internal_to_saved[:3, 3].tolist(), dtype=torch.float32)
    scale = torch.tensor(dataparser_scale, dtype=torch.float32)
    means_out = (means / scale) @ rotation.T + translation
    scales_out = scales - torch.log(scale)
    quat_rot = matrix_to_quaternion(rotation)
    quats_out = quaternion_multiply(quat_rot.expand(quats.shape[0], -1), quats)
    quats_out = torch.nn.functional.normalize(quats_out, dim=-1)
    normals_out = torch.nn.functional.normalize(normals @ rotation.T, dim=-1)
    return means_out, scales_out, quats_out, normals_out


def property_names(num_f_rest: int, num_scales: int, num_rots: int) -> list[str]:
    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += [f"f_dc_{i}" for i in range(3)]
    names += [f"f_rest_{i}" for i in range(num_f_rest)]
    names += ["opacity"]
    names += [f"scale_{i}" for i in range(num_scales)]
    names += [f"rot_{i}" for i in range(num_rots)]
    return names


def write_binary_ply(path: Path, attributes: np.ndarray, names: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"ply\n")
        f.write(b"format binary_little_endian 1.0\n")
        f.write(f"element vertex {attributes.shape[0]}\n".encode("ascii"))
        for name in names:
            f.write(f"property float {name}\n".encode("ascii"))
        f.write(b"end_header\n")
        attributes.astype("<f4", copy=False).tofile(f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-ckpt", type=Path, required=True)
    parser.add_argument("--dataparser-transforms-json", type=Path, required=True)
    parser.add_argument("--dataset-transforms-json", type=Path, required=True)
    parser.add_argument("--output-ply", type=Path, required=True)
    args = parser.parse_args()

    ckpt = torch.load(args.input_ckpt, map_location="cpu")
    state = ckpt.get("pipeline") or ckpt.get("state_dict") or ckpt
    means = state["_model.gauss_params.means"].detach().cpu().float()
    scales = state["_model.gauss_params.scales"].detach().cpu().float()
    quats = state["_model.gauss_params.quats"].detach().cpu().float()
    normals = state["_model.gauss_params.normals"].detach().cpu().float()
    features_dc = state["_model.gauss_params.features_dc"].detach().cpu().float()
    features_rest = state["_model.gauss_params.features_rest"].detach().cpu().float()
    opacities = state["_model.gauss_params.opacities"].detach().cpu().float()

    dataparser_scale, dataparser_transform = load_dataparser_transform(args.dataparser_transforms_json)
    applied_transform = load_applied_transform(args.dataset_transforms_json)
    means, scales, quats, normals = transform_to_dataset_frame(
        means,
        scales,
        quats,
        normals,
        dataparser_scale,
        dataparser_transform,
        applied_transform,
    )

    xyz = means.numpy().astype(np.float32)
    nrm = normals.numpy().astype(np.float32)
    f_dc = features_dc.numpy().astype(np.float32)
    f_rest = features_rest.transpose(1, 2).reshape(features_rest.shape[0], -1).numpy().astype(np.float32)
    opacity = opacities.numpy().astype(np.float32)
    scale = scales.numpy().astype(np.float32)
    rotation = quats.numpy().astype(np.float32)
    attrs = np.concatenate((xyz, nrm, f_dc, f_rest, opacity, scale, rotation), axis=1)
    write_binary_ply(
        args.output_ply,
        attrs,
        property_names(f_rest.shape[1], scale.shape[1], rotation.shape[1]),
    )
    print(f"Exported {attrs.shape[0]} Gaussians to {args.output_ply}")


if __name__ == "__main__":
    main()
