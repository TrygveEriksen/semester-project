"""Ground truth for evaluation: dynamic-region masks and projected LiDAR depth."""

from __future__ import annotations

import io
import logging

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image

import ncore.data

from ncore.impl.data.stores import IndexedTarStore, open_compressed_consolidated
from ncore.impl.sensors.camera import CameraModel


logger = logging.getLogger(__name__)

# The paper's dynamic region: "vehicle and movable-object pixels". These are the
# movable classes of the NRE Mask2Former (Cityscapes-style) label set.
DYNAMIC_SSEG_CLASSES = ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")


def local_path(path: str | Path) -> Path:
    """Filesystem path of a local path or ``file://`` URI (the dataset passes UPath URIs)."""

    text = str(path)
    return Path(text[len("file://") :] if text.startswith("file://") else text)


def camera_static_mask(camera_sensor: ncore.data.CameraSensorProtocol) -> np.ndarray | None:
    """Union of the camera's static NCore masks (e.g. ``ego``: the hood), True = excluded."""

    masks = [np.asarray(image) > 0 for image in camera_sensor.get_mask_images().values()]
    return np.logical_or.reduce(masks) if masks else None


class SemanticSegmentationStore:
    """Per-frame semantic segmentation from an NRE aux store (``*.aux.sseg.zarr.itar``).

    The store holds one PNG of class ids per camera frame, keyed by the frame's END
    timestamp, and lists the class names in each camera group's ``stuff_classes``.
    """

    def __init__(self, itar_path: Path, max_timestamp_gap_us: int = 5_000) -> None:
        self.path = itar_path
        self.max_timestamp_gap_us = max_timestamp_gap_us
        root = open_compressed_consolidated(IndexedTarStore(str(itar_path), mode="r"), mode="r")
        self._groups = root["aux/semantic_segmentation"]
        self._keys: dict[str, np.ndarray] = {}
        self._dynamic_ids: dict[str, np.ndarray] = {}

    @classmethod
    def find(cls, ncore_json_path: str | Path) -> "SemanticSegmentationStore | None":
        """Locate the aux store next to a sequence JSON, as written by nre-tools."""

        candidates = sorted(local_path(ncore_json_path).parent.glob("*.aux.sseg.zarr.itar"))
        if not candidates:
            return None
        if len(candidates) > 1:
            logger.warning("Several sseg stores next to %s; using %s", ncore_json_path, candidates[0])
        return cls(candidates[0])

    def has_camera(self, camera_id: str) -> bool:
        return camera_id in self._groups

    def _camera_index(self, camera_id: str) -> tuple[np.ndarray, np.ndarray]:
        if camera_id not in self._keys:
            group = self._groups[camera_id]
            self._keys[camera_id] = np.array(sorted(int(key) for key in group.array_keys()), dtype=np.int64)
            classes = list(group.attrs["stuff_classes"])
            self._dynamic_ids[camera_id] = np.array(
                [classes.index(name) for name in DYNAMIC_SSEG_CLASSES if name in classes], dtype=np.uint8
            )
        return self._keys[camera_id], self._dynamic_ids[camera_id]

    def dynamic_mask(self, camera_id: str, end_timestamp_us: int) -> np.ndarray | None:
        """Boolean (H, W) mask of movable-class pixels at the store's resolution, or None."""

        if not self.has_camera(camera_id):
            return None
        keys, dynamic_ids = self._camera_index(camera_id)
        nearest = int(np.abs(keys - end_timestamp_us).argmin())
        if abs(int(keys[nearest]) - end_timestamp_us) > self.max_timestamp_gap_us:
            return None
        encoded = self._groups[camera_id][str(keys[nearest])][()]
        labels = np.asarray(Image.open(io.BytesIO(encoded)))
        return np.isin(labels, dynamic_ids)


class LidarDepthProjector:
    """Projects the LiDAR sweep closest in time to a camera frame into that camera.

    Points are moved to the world frame with the sweep's END pose (NCore stores
    motion-compensated points in the END sensor frame) and projected with the
    camera's rolling-shutter model. Each pixel keeps the closest return; the value
    is the range from the camera centre, which matches gsplat's along-ray hit
    distance (AbsRel and delta_1 are identical for z-depth since both sides scale
    by the same per-pixel cosine).

    The LiDAR sits higher than the cameras and sees past their occluders (road under
    the hood, buildings through a fence), so a return projected next to clearly
    closer returns is treated as occluded and dropped (``occlusion_window`` > 0).
    """

    def __init__(
        self,
        sequence_loader: ncore.data.SequenceLoaderProtocol,
        lidar_id: str | None = None,
        max_depth_m: float | None = 80.0,
        occlusion_window: float = 0.01,
        occlusion_tolerance: float = 0.1,
        device: torch.device = torch.device("cuda"),
    ) -> None:
        lidar_ids = list(sequence_loader.lidar_ids)
        if not lidar_ids:
            raise ValueError("Sequence has no LiDAR; depth metrics need one")
        self.lidar = sequence_loader.get_lidar_sensor(lidar_id or lidar_ids[0])
        self.max_depth_m = max_depth_m
        self.occlusion_window = occlusion_window  # window width as a fraction of the image width; 0 disables
        self.occlusion_tolerance = occlusion_tolerance
        self.device = device
        start = self.lidar.get_frames_timestamps_us(ncore.data.FrameTimepoint.START).astype(np.int64)
        end = self.lidar.get_frames_timestamps_us(ncore.data.FrameTimepoint.END).astype(np.int64)
        self._mid_timestamps_us = (start + end) // 2
        self._cached_frame: tuple[int, torch.Tensor] | None = None

    def _world_points(self, frame_idx: int) -> torch.Tensor:
        """World-frame points in float64; NCore worlds may be geo-referenced (large offsets)."""

        if self._cached_frame is None or self._cached_frame[0] != frame_idx:
            cloud = self.lidar.get_frame_point_cloud(frame_idx, motion_compensation=True, with_start_points=False)
            T_sensor_world = self.lidar.get_frames_T_sensor_target("world", frame_idx, ncore.data.FrameTimepoint.END)
            xyz = np.asarray(cloud.xyz_m_end, dtype=np.float64)
            world = xyz @ T_sensor_world[:3, :3].T + T_sensor_world[:3, 3]
            self._cached_frame = (frame_idx, torch.from_numpy(world).to(self.device))
        return self._cached_frame[1]

    @staticmethod
    def _recentred(T_world_sensor: np.ndarray, origin: np.ndarray) -> np.ndarray:
        """World->sensor transform for points expressed relative to ``origin``."""

        T = np.array(T_world_sensor, dtype=np.float64)
        T[:3, 3] = T[:3, :3] @ origin + T[:3, 3]
        return T

    def range_image(
        self,
        camera_sensor: ncore.data.CameraSensorProtocol,
        camera_frame_idx: int,
        camera_model: CameraModel,
        out_height: int,
        out_width: int,
    ) -> torch.Tensor:
        """Sparse (out_height, out_width) range image; 0 marks pixels without a return.

        ``camera_model`` is the camera at render resolution; image points are scaled
        to the output size, so the output may be a resized version of it.
        """

        start_us = int(camera_sensor.get_frame_timestamp_us(camera_frame_idx, ncore.data.FrameTimepoint.START))
        end_us = int(camera_sensor.get_frame_timestamp_us(camera_frame_idx, ncore.data.FrameTimepoint.END))
        lidar_idx = int(np.abs(self._mid_timestamps_us - (start_us + end_us) // 2).argmin())

        T_world_sensor_start = camera_sensor.get_frames_T_source_sensor(
            "world", camera_frame_idx, ncore.data.FrameTimepoint.START
        )
        T_world_sensor_end = camera_sensor.get_frames_T_source_sensor(
            "world", camera_frame_idx, ncore.data.FrameTimepoint.END
        )
        # Project in a camera-centred frame so float32 keeps millimetre precision.
        origin = -T_world_sensor_start[:3, :3].T @ T_world_sensor_start[:3, 3]
        points = (self._world_points(lidar_idx) - torch.from_numpy(origin).to(self.device)).float()
        projection = camera_model.world_points_to_image_points_shutter_pose(
            points,
            self._recentred(T_world_sensor_start, origin),
            self._recentred(T_world_sensor_end, origin),
            return_T_world_sensors=True,
            return_valid_indices=True,
        )
        out = torch.zeros(out_height, out_width, device=self.device)
        if projection.image_points.numel() == 0:
            return out
        indices = projection.valid_indices.reshape(-1)
        T = projection.T_world_sensors
        points_cam = (T[:, :3, :3] @ points[indices].unsqueeze(-1)).squeeze(-1) + T[:, :3, 3]
        ranges = points_cam.norm(dim=-1)

        resolution = camera_model.resolution
        sx = out_width / float(resolution[0])
        sy = out_height / float(resolution[1])
        u = torch.floor(projection.image_points[:, 0] * sx).long()
        v = torch.floor(projection.image_points[:, 1] * sy).long()
        keep = (u >= 0) & (u < out_width) & (v >= 0) & (v < out_height) & (ranges > 0)
        if self.max_depth_m is not None:
            keep &= ranges <= self.max_depth_m
        flat = torch.full((out_height * out_width,), torch.inf, device=self.device)
        flat.scatter_reduce_(0, v[keep] * out_width + u[keep], ranges[keep], reduce="amin")
        ranges_image = flat.view(out_height, out_width)
        if self.occlusion_window > 0:
            size = max(3, int(round(self.occlusion_window * out_width)) | 1)
            nearest = -F.max_pool2d(-ranges_image[None, None], size, stride=1, padding=size // 2)[0, 0]
            ranges_image[ranges_image > nearest * (1.0 + self.occlusion_tolerance)] = torch.inf
        ranges_image[torch.isinf(ranges_image)] = 0.0
        return ranges_image
