import pathlib
import numpy as np
import open3d as o3d
from mpmath import nint_distance
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
from typing import Iterator, Tuple
import dztimer

timer = dztimer.Timing()

def iter_input_dir(input_dir: str) -> Iterator[Tuple[str, np.ndarray]]:
    input_path = pathlib.Path(input_dir)
    pcd_files = sorted(input_path.glob("*.pcd"))
    for pcd_file in pcd_files:
        stem = pcd_file.stem
        # --- read point cloud ---
        pcd = o3d.io.read_point_cloud(pcd_file)
        points = np.asarray(pcd.points)
        yield stem, points

def get_colors(labels) -> o3d.utility.Vector3dVector:
    # get colors per cluster
    max_label = labels.max()
    colors = plt.get_cmap("tab20")(labels / (max_label + 1))[:, :3]
    # Make noise (if any label = -1) black
    colors[labels == -1] = [0, 0, 0]

    return o3d.utility.Vector3dVector(colors)


def filter_clusters(points, labels, min_points=50):
    filtered_points = []

    for label in np.unique(labels):
        if label == -1:
            continue  # skip noise

        cluster = points[labels == label]

        if len(cluster) < min_points:
            filtered_points.append(cluster)

    if len(filtered_points) == 0:
        return np.empty((0, 3), dtype=points.dtype)

    return np.vstack(filtered_points)

import numpy as np

def filter_clusters_keep_labels(points, labels, min_points=50):
    """
    Keep only clusters with less than min_points points.
    Preserves labels alignment with points.

    Args:
        points: (N,3) array
        labels: (N,) cluster labels
        min_points: threshold

    Returns:
        filtered_points, filtered_labels
    """

    # Count points per cluster
    unique_labels, counts = np.unique(labels, return_counts=True)

    # Select labels above threshold
    valid_labels = unique_labels[counts < min_points]

    # Optional: remove noise (-1)
    valid_labels = valid_labels[valid_labels != -1]

    # Build mask
    mask = np.isin(labels, valid_labels)

    # Apply filter
    filtered_points = points[mask]
    filtered_labels = labels[mask]

    unique_labels = np.unique(filtered_labels)
    label_map = {old: new for new, old in enumerate(unique_labels)}

    filtered_labels = np.array([label_map[l] for l in filtered_labels])

    return filtered_points, filtered_labels

def save_pcd(filtered_points, filtered_labels,  path):
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(filtered_points)

    # Assign colors
    pcd.colors = get_colors(filtered_labels)

    # =========================
    # Save as ASCII PCD
    # =========================

    o3d.io.write_point_cloud(path, pcd, write_ascii=True)

def process_frame(point_cloud):

    timer[2][0].start("To np array")
    points = np.asarray(point_cloud.points)
    timer[2][0].stop()

    timer[2][1].start("DBSCAN - np")
    labels = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).cluster_dbscan(eps=1.5, min_points=10))
    timer[2][1].stop()

    timer[2][2].start("Filtered")
    filtered_points, filtered_labels = filter_clusters_keep_labels(points, labels, min_points=150)
    timer[2][2].stop()

    return filtered_points, filtered_labels

class UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)

class ClusterAccumulator:
    def __init__(self, threshold = 1.0):
        self.clusters = {}          # id → cluster
        self.threshold = threshold
        self.next_id = 0
        self.uf = UnionFind([])     # dynamic

    def cluster_distance_min(self, A, B):
        dists = cdist(A, B)
        return dists.min()

    def add_cluster(self, points, frame_id):

        current_id = self.next_id
        self.next_id += 1

        centroid = points.mean(axis=0)

        self.clusters[current_id] = {
            "id": current_id,
            "frame": frame_id,
            "points": points,
            "centroid": centroid
        }

        self.uf.parent[current_id] = current_id

        # connect to previous clusters
        min_distance_id = None
        min_distance = np.finfo(float).max
        for other_id, other in self.clusters.items():
            if other_id == current_id:
                continue

            distance = self.cluster_distance_min(points, other["points"])
            if distance < min_distance:
                min_distance_id = other_id
                min_distance = distance

        if min_distance < self.threshold:
            self.uf.union(current_id, min_distance_id)


def accumulate(points, labels, frame_id, accumulator):

    for label in np.unique(labels):
        if label == -1:
            continue
        cluster_pts = points[labels == label]
        accumulator.add_cluster(cluster_pts, frame_id)

def build_connected_components(accumulator):

    groups = {}

    for cid in accumulator.clusters:
        root = accumulator.uf.find(cid)
        groups.setdefault(root, []).append(cid)

    return groups

# m/sec
def compute_velocity(positions, dt = 0.05):
    # differences between consecutive positions
    diffs = np.diff(positions, axis=0)   # shape: (T-1, 3)

    # velocity vectors
    velocities = diffs / dt              # shape: (T-1, 3)

    velocity = np.median(velocities, axis=0)

    return velocity

def compute_velocities(accumulator, groups):

    velocities = []

    centroids = []

    for i, (_, cluster_ids) in enumerate(groups.items()):

        for cid in cluster_ids:

            if cid not in accumulator.clusters:
                continue

            cluster = accumulator.clusters[cid]

            centroids.append(cluster["centroid"])

        positions = np.vstack(centroids)

        velocity = compute_velocity(positions)

        velocities.append(velocity)

    if len(velocities) == 0:
        return None

    return velocities

def build_global_cloud_motion(accumulator, groups, velocities, velocity_threshold=0.5):
    import numpy as np
    import open3d as o3d

    all_points = []
    all_colors = []

    for i, (_, cluster_ids) in enumerate(groups.items()):

        # ✅ get velocity (default = 0)
        velocity = velocities[i]

        abs_velocity = np.linalg.norm(velocity)

        # ✅ assign color
        if abs_velocity > velocity_threshold:
            color = np.array([1.0, 0.0, 0.0])  # red (dynamic)
        else:
            color = np.array([0.0, 1.0, 0.0])  # green (static)

        for cid in cluster_ids:
            if cid not in accumulator.clusters:
                continue

            cluster = accumulator.clusters[cid]
            pts = cluster.get("points")

            if pts is None or len(pts) == 0:
                continue


            all_points.append(pts)
            colors = np.repeat(color[None, :], len(pts), axis=0)
            all_colors.append(colors)

    if not all_points:
        return None

    points = np.vstack(all_points)
    colors = np.vstack(all_colors)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd

def build_global_cloud(accumulator, groups):
    all_points = []
    all_colors = []

    for i, (_, cluster_ids) in enumerate(groups.items()):

        # deterministic color per component
        rng = np.random.default_rng(seed=i)
        color = rng.random(3)

        for cid in cluster_ids:
            if cid not in accumulator.clusters:
                continue

            cluster = accumulator.clusters[cid]
            pts = cluster.get("points")

            if pts is None or len(pts) == 0:
                continue

            all_points.append(pts)

            colors = np.repeat(color[None, :], len(pts), axis=0)
            all_colors.append(colors)

    if len(all_points) == 0:
        return None

    points = np.vstack(all_points)
    colors = np.vstack(all_colors)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd

if __name__ == '__main__':

    input_dir = "../data/00/res/"
    output_dir = "../data/00/seg/"

    output_path = pathlib.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    accumulator = ClusterAccumulator()

    timer[0].start("Object detection")

    for idx, (stem, points) in enumerate(iter_input_dir(input_dir)):

        filename = stem + ".pcd"
        print("processed = ", filename)

        timer[1].start("Reading")
        input_path = pathlib.Path(input_dir + filename)
        input_pcd = o3d.io.read_point_cloud(input_path)
        timer[1].stop()

        timer[2].start("Segmentation")
        points, labels = process_frame(input_pcd)
        timer[2].stop()

        timer[3].start("Accumulator")
        accumulate(points, labels, stem, accumulator)
        timer[3].stop()

        timer[5].start("Save")
        output_path = pathlib.Path(output_dir + filename)
        save_pcd(points, labels, output_path)
        timer[5].stop()

    timer[4].start("Build Connected Components")
    groups = build_connected_components(accumulator)
    timer[4].stop()

    timer[6].start("Build Global Map")
    global_pcd = build_global_cloud(accumulator, groups)
    # velocities = compute_velocities(accumulator, groups)
    # global_pcd = build_global_cloud_motion(accumulator, groups, velocities)
    timer[6].stop()

    timer[7].start("Save Global Map")
    o3d.io.write_point_cloud("../data/00/" + "global_map.pcd", global_pcd, write_ascii=True)
    print("Saved:", "global_map")
    timer[7].stop()

    timer[0].stop()
    timer.print(title="Total", random_colors=True)