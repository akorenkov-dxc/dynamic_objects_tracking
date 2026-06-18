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

def test_reverse():
    # define data and query points
    points = np.array([
        [0.1, 0.1, 0.1],
        [0.9, 0.9, 0.9],
        [0.5, 0.5, 0.5],
        [1.7, 1.7, 1.7],
        [1.8, 1.8, 1.8],
        [0.3, 2.4, 1.4]], dtype=np.float32)

    queries = np.array([
        [1.0, 1.0, 1.0],
        [0.5, 2.0, 2.0],
        [0.5, 2.1, 2.1],
        [100, 100, 100],
    ], dtype=np.float32)

    static_points, dynamic_points = move_dense_queries_to_points(points, queries, 1.0, 1)

    print(static_points)
    print(dynamic_points)


def test_nearest_neighbor_search():
    # define data and query points
    points = np.array([
        [0.1, 0.1, 0.1],
        [0.9, 0.9, 0.9],
        [0.5, 0.5, 0.5],
        [1.7, 1.7, 1.7],
        [1.8, 1.8, 1.8],
        [0.3, 2.4, 1.4]], dtype=np.float32)

    queries = np.array([
        [1.0, 1.0, 1.0],
        [0.5, 2.0, 2.0],
        [0.5, 2.1, 2.1],
        [100, 100, 100],
    ], dtype=np.float32)

    nns = o3d.core.nns.NearestNeighborSearch(points)
    nns.fixed_radius_index(radius=1.0)

    neighbors_index, neighbors_distance, neighbors_splits = nns.fixed_radius_search(queries, radius=1.0, sort=True)

    print(neighbors_index)
    print(neighbors_distance)
    print(neighbors_splits)

    for i, (start_i, end_i) in enumerate(zip(neighbors_splits, neighbors_splits[1:])):
        start_i = start_i.item()
        end_i = end_i.item()
        print(f"query_point {i} has the neighbors {neighbors_index[start_i:end_i].numpy()} "
              f"with squared distances {neighbors_distance[start_i:end_i].numpy()}")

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


if __name__ == '__main__':
    # temporal_filter = TemporalConsistencyFilter()
    test_nearest_neighbor_search()
    test_reverse()
