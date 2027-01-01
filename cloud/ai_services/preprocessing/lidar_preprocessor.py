"""LiDAR point-cloud preprocessing for the inference services.

Pipeline (order matters):

    validate -> finite filter -> ROI crop -> ground removal
    -> voxel downsampling -> radius outlier removal

All thresholds are in metres, vehicle frame (x forward, y left, z up).
The output keeps any extra columns beyond xyz (e.g. intensity) aligned
with the surviving rows.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "roi_m": {
        "x": (0.0, 70.0),        # forward range of interest
        "y": (-35.0, 35.0),      # lateral range of interest
        "z": (-3.0, 3.0),        # vertical range of interest
    },
    "ground_z_threshold_m": -1.4,   # points below this are ground returns
    "voxel_size_m": 0.15,
    "outlier_removal": True,
    "outlier_radius_m": 0.3,
    "outlier_min_neighbors": 3,
}


class LidarPreprocessor:
    """Point-cloud conditioning shared by all LiDAR-based models."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = {**DEFAULT_CONFIG, **(config or {})}
        roi = self.config["roi_m"]
        self._roi: Dict[str, Tuple[float, float]] = {
            axis: (float(bounds[0]), float(bounds[1])) for axis, bounds in roi.items()
        }

    # ------------------------------------------------------------------ #
    # Validation (public static: unit-test target)
    # ------------------------------------------------------------------ #
    @staticmethod
    def validate_point_cloud(point_cloud: Any) -> None:
        """Raise ``ValueError`` unless *point_cloud* is a usable Nx3(+) array."""
        if not isinstance(point_cloud, np.ndarray):
            raise ValueError("point_cloud must be a numpy.ndarray")
        if point_cloud.ndim != 2:
            raise ValueError(f"point_cloud must be 2-D, got ndim={point_cloud.ndim}")
        if point_cloud.shape[1] < 3:
            raise ValueError(f"point_cloud needs >= 3 columns, got {point_cloud.shape[1]}")
        if point_cloud.shape[0] < 1:
            raise ValueError("point_cloud is empty")
        if not np.isfinite(point_cloud[:, :3]).all():
            raise ValueError("point_cloud contains non-finite xyz values")

    # ------------------------------------------------------------------ #
    # Main entry point
    # ------------------------------------------------------------------ #
    def preprocess(self, point_cloud: np.ndarray) -> np.ndarray:
        """Run the full conditioning pipeline; returns filtered points."""
        self.validate_point_cloud(point_cloud)
        cloud = point_cloud

        cloud = self.filter_finite(cloud)
        cloud = self.crop_roi(cloud)
        cloud = self.remove_ground(cloud)
        cloud = self.voxel_downsample(cloud, float(self.config["voxel_size_m"]))
        if self.config["outlier_removal"]:
            cloud = self.remove_outliers(
                cloud,
                radius_m=float(self.config["outlier_radius_m"]),
                min_neighbors=int(self.config["outlier_min_neighbors"]),
            )
        return cloud

    # ------------------------------------------------------------------ #
    # Pipeline steps (public statics: unit-test targets)
    # ------------------------------------------------------------------ #
    @staticmethod
    def filter_finite(cloud: np.ndarray) -> np.ndarray:
        """Drop rows whose xyz contain NaN/inf."""
        return cloud[np.isfinite(cloud[:, :3]).all(axis=1)]

    def crop_roi(self, cloud: np.ndarray) -> np.ndarray:
        """Keep points inside the configured rectangular ROI."""
        mask = np.ones(cloud.shape[0], dtype=bool)
        for axis, (low, high) in self._roi.items():
            column = cloud[:, {"x": 0, "y": 1, "z": 2}[axis]]
            mask &= (column >= low) & (column <= high)
        return cloud[mask]

    def remove_ground(self, cloud: np.ndarray) -> np.ndarray:
        """Drop ground returns below the configured z threshold.

        A production stack uses a fitted ground plane; a height cut is a
        conservative approximation that never removes elevated obstacles.
        """
        threshold = float(self.config["ground_z_threshold_m"])
        return cloud[cloud[:, 2] >= threshold]

    @staticmethod
    def voxel_downsample(cloud: np.ndarray, voxel_size: float) -> np.ndarray:
        """Replace each occupied voxel with the centroid of its points."""
        if cloud.shape[0] == 0 or voxel_size <= 0:
            return cloud
        keys = np.floor(cloud[:, :3] / voxel_size).astype(np.int64)
        unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        centroids = np.zeros((unique_keys.shape[0], 3), dtype=np.float64)
        counts = np.zeros(unique_keys.shape[0], dtype=np.float64)
        np.add.at(centroids, inverse, cloud[:, :3])
        np.add.at(counts, inverse, 1.0)
        centroids /= counts[:, None]
        # Preserve extra columns (intensity...) from the first point in each voxel.
        if cloud.shape[1] > 3:
            first_index = np.zeros(unique_keys.shape[0], dtype=np.int64)
            seen = np.zeros(unique_keys.shape[0], dtype=bool)
            for row, voxel_id in enumerate(inverse):
                if not seen[voxel_id]:
                    first_index[voxel_id] = row
                    seen[voxel_id] = True
            extras = cloud[first_index, 3:]
            return np.hstack([centroids, extras])
        return centroids

    @staticmethod
    def remove_outliers(cloud: np.ndarray, radius_m: float,
                        min_neighbors: int) -> np.ndarray:
        """Radius outlier removal: drop points with too few neighbours.

        Uses the same spatial-hash trick as the clustering service, so it
        stays cheap on the downsampled cloud.
        """
        if cloud.shape[0] == 0:
            return cloud
        cells = np.floor(cloud[:, :3] / radius_m).astype(np.int64)
        buckets: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        for i, cell in enumerate(map(tuple, cells)):
            buckets[cell].append(i)

        keep = np.zeros(cloud.shape[0], dtype=bool)
        radius_sq = radius_m * radius_m
        for i, cell in enumerate(map(tuple, cells)):
            neighbours = 0
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for j in buckets.get((cell[0] + dx, cell[1] + dy, cell[2] + dz), ()):
                            if j != i:
                                diff = cloud[j, :3] - cloud[i, :3]
                                if float(diff @ diff) <= radius_sq:
                                    neighbours += 1
                    if neighbours >= min_neighbors:
                        break
                if neighbours >= min_neighbors:
                    break
            if neighbours >= min_neighbors:
                keep[i] = True
        return cloud[keep]
