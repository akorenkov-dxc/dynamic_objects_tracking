#!/usr/bin/env python3
"""Dynamic object removal CLI.

This tool removes points that lie inside detected 3D bounding boxes.
It follows the same practical idea as the `dynamic_object_removal` ROS node:
crop each incoming point cloud by detected object boxes and keep only static points.
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from collections import Counter
from typing import Iterator, Tuple
from pathlib import Path

import argparse
import numpy as np
import open3d as o3d
import dztimer

DEFAULT_TEMPORAL_VOXEL_SIZE = 0.1
DEFAULT_WINDOW_SIZE = 5
DEFAULT_MIN_HITS = 4
DEFAULT_REVERT_RADIUS_SEARCH = 1.0 #
DEFAULT_REVERT_NEIGHBOR_THRESHOLD = 1.0

# DEFAULT_TEMPORAL_VOXEL_SIZE = 0.10
# DEFAULT_WINDOW_SIZE = 5
# DEFAULT_MIN_HITS = 4

timer = dztimer.Timing()

def move_dense_queries_to_points(points, queries,
                                 radius= DEFAULT_REVERT_RADIUS_SEARCH,
                                 threshold= DEFAULT_REVERT_NEIGHBOR_THRESHOLD):
    """
    Move query points with more than 'threshold' neighbors into points.

    Args:
        points (Nx3 np.ndarray)
        queries (Mx3 np.ndarray)
        radius (float)
        threshold (int)

    Returns:
        new_points, new_queries
    """

    timer[1].start("NearestNeighborSearch")

    # Build search structure
    nns = o3d.core.nns.NearestNeighborSearch(o3d.core.Tensor(points, dtype=o3d.core.Dtype.Float32))
    nns.fixed_radius_index(radius)

    # Query neighbors
    queries_tensor = o3d.core.Tensor(queries, dtype=o3d.core.Dtype.Float32)

    indices, distances, splits = nns.fixed_radius_search(queries_tensor, radius=radius, sort=False)

    # Convert splits to numpy
    splits = splits.numpy()

    timer[1].stop()

    timer[2].start("Revert")

    keep_mask = np.ones(len(queries), dtype=bool)

    # Count neighbors per query
    counts = splits[1:] - splits[:-1]

    moved_points = 0
    for i, count in enumerate(counts):
        if count >= threshold:
            keep_mask[i] = False   # mark for moving to points
            moved_points += 1

    print(" moved points = ", moved_points)

    # Separate queries
    queries_keep = queries[keep_mask]
    queries_move = queries[~keep_mask]

    # Add moved queries to points
    new_points = np.vstack((points, queries_move))

    timer[2].stop()

    return new_points, queries_keep

def np_points_2_point_cloud(points: np.ndarray):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    return pcd


@dataclass
class TemporalConsistencyFilter:
    voxel_size: float = DEFAULT_TEMPORAL_VOXEL_SIZE
    window_size: int = DEFAULT_WINDOW_SIZE
    min_hits: int = DEFAULT_MIN_HITS

    def __post_init__(self) -> None:
        if self.voxel_size <= 0.0:
            raise ValueError("voxel_size must be positive")
        if self.window_size <= 0:
            raise ValueError("window_size must be positive")
        if self.min_hits <= 0:
            raise ValueError("min_hits must be positive")
        self._history: deque[set[tuple[int, int, int]]] = deque(maxlen=self.window_size)
        self._voxel_hits: Counter[tuple[int, int, int]] = Counter()

    def filter(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

        timer[0].start("Filter")

        if points.size == 0 or len(points) == 0:
            return points, np.ones(0, dtype=bool)

        voxels = np.floor(points / self.voxel_size).astype(np.int64)
        frame_voxels = {tuple(v) for v in np.unique(voxels, axis=0)}

        if self._history.maxlen and len(self._history) >= self._history.maxlen:
            old_frame = self._history.popleft()
            for voxel in old_frame:
                self._voxel_hits[voxel] -= 1
                if self._voxel_hits[voxel] <= 0:
                    del self._voxel_hits[voxel]

        self._history.append(frame_voxels)
        for voxel in frame_voxels:
            self._voxel_hits[voxel] += 1

        point_voxels = [tuple(v) for v in voxels]
        keep_mask = np.fromiter(
            (self._voxel_hits[voxel] >= self.min_hits for voxel in point_voxels),
            dtype=bool,
            count=points.shape[0],
        )

        timer[0].stop()

        return points[keep_mask], points[np.logical_not(keep_mask)]


def iter_input_dir(input_dir: str) -> Iterator[Tuple[str, np.ndarray]]:
    input_path = Path(input_dir)
    pcd_files = sorted(input_path.glob("*.pcd"))
    for pcd_file in pcd_files:
        stem = pcd_file.stem
        # --- read point cloud ---
        pcd = o3d.io.read_point_cloud(pcd_file)
        points = np.asarray(pcd.points)
        yield stem, points


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Temporal dynamic object removal")
    parser.add_argument(
        "--parent-dir",
        type=str,
        default="../../../data/00/",
        help="Base path for dataset directories"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Input PCD directory (overrides --parent-dir)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for processed PCD files"
    )
    parser.add_argument(
        "--save-static",
        action="store_true",
        help="Also save global static and dynamic maps"
    )
    args = parser.parse_args()

    parent_dir = Path(args.parent_dir)
    input_dir = Path(args.input_dir) if args.input_dir else parent_dir / "pcd"
    output_dir = Path(args.output_dir) if args.output_dir else parent_dir / "res"

    output_dir.mkdir(parents=True, exist_ok=True)

    timer.start("Dynamic Object Removal")

    temporal_filter = TemporalConsistencyFilter()

    mixed_map = o3d.geometry.PointCloud()
    static_map = o3d.geometry.PointCloud()
    dynamic_map = o3d.geometry.PointCloud()

    for idx, (stem, points) in enumerate(iter_input_dir(input_dir)):

        static_filtered, dynamic_filtered = temporal_filter.filter(points)
        if len(static_filtered) == 0:
            continue

        static_points, dynamic_points = move_dense_queries_to_points(static_filtered, dynamic_filtered)
        # static_points = static_filtered
        # dynamic_points = dynamic_filtered

        mixed_pcd = np_points_2_point_cloud(points)
        static_pcd = np_points_2_point_cloud(static_points)
        dynamic_pcd = np_points_2_point_cloud(dynamic_points)

        filename = output_dir / f"{stem}.pcd"
        print("processed = ", filename)

        #o3d.io.write_point_cloud(Path(filename), static_pcd, write_ascii = True)
        o3d.io.write_point_cloud(Path(filename), dynamic_pcd, write_ascii=True)

        mixed_map += mixed_pcd
        static_map += static_pcd
        dynamic_map += dynamic_pcd

    o3d.io.write_point_cloud(Path(parent_dir / "mixed_map.pcd"), mixed_map, write_ascii=True)
    o3d.io.write_point_cloud(Path(parent_dir / "static_map.pcd"), static_map, write_ascii=True)
    o3d.io.write_point_cloud(Path(parent_dir / "dynamic_map.pcd"), dynamic_map, write_ascii=True)

    timer.stop()
    timer.print(title="Total", random_colors=True)
