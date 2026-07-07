import csv
import datetime
import os
import uuid
from typing import Any, Optional

import cv2
import numpy as np


METADATA_FIELDS = [
    "sample_id",
    "timestamp",
    "demo",
    "sampling_mode",
    "image_path",
    "video_path",
    "marker_csv_path",
    "marker_npy_path",
    "depth_image_path",
    "depth_npy_path",
    "camera_device",
    "width",
    "height",
    "fps",
    "frame_count",
    "notes",
]


def timestamp_now() -> tuple[str, str]:
    now = datetime.datetime.now().astimezone()
    return now.strftime("%Y%m%d_%H%M%S_%f"), now.isoformat(timespec="milliseconds")


def new_sample_id(prefix: str) -> str:
    compact_timestamp, _ = timestamp_now()
    return f"{prefix}_{compact_timestamp}_{uuid.uuid4().hex[:6]}"


def absolute_path(path: Optional[str]) -> str:
    return os.path.abspath(path) if path else ""


class MetadataLogger:
    """Append one row per capture event to a shared metadata.csv file."""

    def __init__(self, folder: str, demo: str):
        self.demo = demo
        self.set_folder(folder)

    def set_folder(self, folder: str) -> None:
        self.folder = absolute_path(folder)
        os.makedirs(self.folder, exist_ok=True)
        self.csv_path = os.path.join(self.folder, "metadata.csv")

    def log(self, sampling_mode: str, **values: Any) -> dict[str, Any]:
        _, iso_timestamp = timestamp_now()
        row = {field: "" for field in METADATA_FIELDS}
        row.update(
            {
                "sample_id": values.pop("sample_id", new_sample_id(self.demo)),
                "timestamp": values.pop("timestamp", iso_timestamp),
                "demo": self.demo,
                "sampling_mode": sampling_mode,
            }
        )
        row.update({key: value for key, value in values.items() if key in row})

        for key in (
            "image_path",
            "video_path",
            "marker_csv_path",
            "marker_npy_path",
            "depth_image_path",
            "depth_npy_path",
        ):
            row[key] = absolute_path(row[key])

        write_header = not os.path.isfile(self.csv_path) or os.path.getsize(self.csv_path) == 0
        with open(self.csv_path, "a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=METADATA_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        return row


def save_rgb_image(image: np.ndarray, folder: str, filename: str) -> str:
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, filename)
    if not cv2.imwrite(path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not save image: {path}")
    return absolute_path(path)


def save_depth_data(
    depth_map: np.ndarray, depth_rgb: np.ndarray, folder: str, sample_id: str
) -> tuple[str, str]:
    os.makedirs(folder, exist_ok=True)
    npy_path = os.path.join(folder, f"{sample_id}_depth.npy")
    image_path = os.path.join(folder, f"{sample_id}_depth.png")
    np.save(npy_path, depth_map)
    if not cv2.imwrite(image_path, depth_rgb):
        raise RuntimeError(f"Could not save depth image: {image_path}")
    return absolute_path(image_path), absolute_path(npy_path)
