"""Obstacle detection over LiDAR point clouds.

Clusters a (preprocessed) point cloud into discrete obstacles using
voxel-grid-accelerated euclidean clustering (DBSCAN-style BFS over the
eps-graph), then computes per-obstacle centroids, axis-aligned bounding
boxes and ranges.

Time-to-collision is exposed as a static helper for the tracking layer,
which owns per-obstacle velocity estimates.

The implementation is pure NumPy — deterministic, CPU-only, and free of
heavy geometry dependencies so it can run in the vehicle's safety
partition.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_CONFIG: Dict[str, Any] = {
    "model_name": "lidar_obstaclenet_v1",
    "voxel_size_m": 0.15,             # downsampling voxel edge
    "cluster_eps_m": 0.6,             # max point-to-point distance in a cluster
    "min_cluster_points": 6,          # after downsampling
    "max_obstacles": 64,
    "vehicle_extent_threshold_m": 2.5,   # bbox extent that suggests a vehicle
    "debris_extent_threshold_m": 0.6,    # below this a cluster is "debris"
}


@dataclass
class Obstacle:
    """One clustered obstacle in vehicle coordinates (x fwd, y left, z up)."""

    obstacle_id: int
    centroid: Tuple[float, float, float]
    bbox_min: Tuple[float, float, float]
    bbox_max: Tuple[float, float, float]
    num_points: int
    distance_m: float
    classification: str = "unknown"
    relative_velocity_mps: Optional[float] = None
    ttc_seconds: Optional[float] = None

    @property
    def extents(self) -> Tuple[float, float, float]:
        return tuple(self.bbox_max[i] - self.bbox_min[i] for i in range(3))  # type: ignore[return-value]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "obstacle_id": self.obstacle_id,
            "centroid": [round(v, 3) for v in self.centroid],
            "bbox_min": [round(v, 3) for v in self.bbox_min],
            "bbox_max": [round(v, 3) for v in self.bbox_max],
            "extents_m": [round(v, 3) for v in self.extents],
            "num_points": self.num_points,
            "distance_m": round(self.distance_m, 2),
            "classification": self.classification,
            "relative_velocity_mps": self.relative_velocity_mps,
            "ttc_seconds": (None if self.ttc_seconds is None
                            else round(self.ttc_seconds, 2)),
        }


class ObstacleDetectionService:
    """Voxel downsampling + euclidean clustering + obstacle extraction."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config: Dict[str, Any] = {**DEFAULT_CONFIG, **(config or {})}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def detect(self, point_cloud: np.ndarray) -> List[Obstacle]:
        """Cluster a point cloud into obstacles, nearest first.

        Never raises on clustering faults — a fault yields an empty list
        and an error log (fail-safe: the planner sees "no obstacles" and
        the monitoring stack flags the outage).
        """
        try:
            self.validate_point_cloud(point_cloud)
        except ValueError as exc:
            logger.error("ObstacleDetection: invalid point cloud: %s", exc)
            return []

        try:
            points = np.asarray(point_cloud[:, :3], dtype=np.float64)
            downsampled = self.voxel_downsample(points, float(self.config["voxel_size_m"]))
            if downsampled.shape[0] == 0:
                return []

            clusters = self.euclidean_cluster(
                downsampled,
                eps_m=float(self.config["cluster_eps_m"]),
                min_points=int(self.config["min_cluster_points"]),
            )

            obstacles = [
                self._build_obstacle(index, downsampled[indices])
                for index, indices in enumerate(clusters)
            ]
            obstacles.sort(key=lambda o: o.distance_m)
            for new_id, obstacle in enumerate(obstacles):
                obstacle.obstacle_id = new_id
            return obstacles[: int(self.config["max_obstacles"])]
        except Exception:  # noqa: BLE001 - degrade, never die
            logger.exception("ObstacleDetection: clustering fault")
            return []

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

    @staticmethod
    def estimate_ttc(distance_m: float,
                     closing_speed_mps: Optional[float]) -> Optional[float]:
        """Time-to-collision in seconds; ``None`` when not closing.

        ``closing_speed_mps`` is the obstacle's range rate: positive means
        the gap is shrinking.
        """
        if closing_speed_mps is None or closing_speed_mps <= 0.0:
            return None
        return float(distance_m / closing_speed_mps)

    # ------------------------------------------------------------------ #
    # Geometry primitives (static: unit-test targets)
    # ------------------------------------------------------------------ #
    @staticmethod
    def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
        """Replace each occupied voxel with the centroid of its points."""
        if points.shape[0] == 0 or voxel_size <= 0:
            return points.reshape(0, 3)
        keys = np.floor(points / voxel_size).astype(np.int64)
        unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        sums = np.zeros((unique_keys.shape[0], 3), dtype=np.float64)
        counts = np.zeros(unique_keys.shape[0], dtype=np.float64)
        np.add.at(sums, inverse, points)
        np.add.at(counts, inverse, 1.0)
        return sums / counts[:, None]

    @staticmethod
    def euclidean_cluster(points: np.ndarray, eps_m: float,
                          min_points: int) -> List[np.ndarray]:
        """DBSCAN-style BFS clustering over the eps-neighbourhood graph.

        A spatial hash (cell size = eps) keeps neighbour lookups O(1),
        so clustering stays linear-ish in cloud size on the road.
        """
        n = points.shape[0]
        if n == 0:
            return []

        cells = np.floor(points / eps_m).astype(np.int64)
        buckets: Dict[Tuple[int, int, int], List[int]] = defaultdict(list)
        for i, cell in enumerate(map(tuple, cells)):
            buckets[cell].append(i)

        visited = np.zeros(n, dtype=bool)
        clusters: List[np.ndarray] = []
        eps_sq = eps_m * eps_m

        for seed in range(n):
            if visited[seed]:
                continue
            visited[seed] = True
            queue = [seed]
            component = [seed]
            while queue:
                j = queue.pop()
                cj = cells[j]
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            for k in buckets.get((cj[0] + dx, cj[1] + dy, cj[2] + dz), ()):
                                if visited[k]:
                                    continue
                                diff = points[k] - points[j]
                                if float(diff @ diff) <= eps_sq:
                                    visited[k] = True
                                    queue.append(k)
                                    component.append(k)
            if len(component) >= min_points:
                clusters.append(np.asarray(component, dtype=np.int64))
        return clusters

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _build_obstacle(self, index: int, cluster_points: np.ndarray) -> Obstacle:
        centroid = cluster_points.mean(axis=0)
        bbox_min = cluster_points.min(axis=0)
        bbox_max = cluster_points.max(axis=0)
        return Obstacle(
            obstacle_id=index,
            centroid=tuple(float(v) for v in centroid),
            bbox_min=tuple(float(v) for v in bbox_min),
            bbox_max=tuple(float(v) for v in bbox_max),
            num_points=int(cluster_points.shape[0]),
            distance_m=float(np.linalg.norm(centroid)),
            classification=self._classify(bbox_max - bbox_min),
        )

    def _classify(self, extents: np.ndarray) -> str:
        """Size heuristic pending the learned classifier."""
        max_extent = float(extents.max())
        if max_extent >= float(self.config["vehicle_extent_threshold_m"]):
            return "vehicle"
        if max_extent <= float(self.config["debris_extent_threshold_m"]):
            return "debris"
        return "unknown"
