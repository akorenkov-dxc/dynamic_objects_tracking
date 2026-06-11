import numpy as np
import logging

from scipy.spatial.distance import cdist

logger = logging.getLogger("pipeline")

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
        self.uf = UnionFind([])
        self.objects = {}
        logger.info("ClusterAccumulator created")

    def cluster_distance_min(self, A, B):
        dists = cdist(A, B)
        return dists.min()

    def cluster_distance(self, c1, c2):
        dist = np.linalg.norm(c1 - c2)
        return dist

    def add_cluster(self, frame_id, points):

        current_id = self.next_id
        self.next_id += 1

        centroid = points.mean(axis=0)

        self.clusters[current_id] = {
            "id": current_id,
            "frame_id": frame_id,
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

            #distance = self.cluster_distance_min(points, other["points"])
            distance = self.cluster_distance(centroid, other["centroid"])
            if distance < min_distance and other["frame_id"] != frame_id:
                min_distance_id = other_id
                min_distance = distance

        if min_distance < self.threshold:
            self.uf.union(current_id, min_distance_id)

    def build_connected_components(self):

        self.objects = {}

        for cid in self.clusters:
            root = self.uf.find(cid)
            self.objects.setdefault(root, []).append(cid)

    def get_objects(self):
        if len(self.objects) == 0:
            self.build_connected_components()
        return self.objects

    def accumulate(self, points, labels, frame_id):

        for label in np.unique(labels):
            if label == -1:
                continue
            cluster_pts = points[labels == label]
            self.add_cluster(frame_id, cluster_pts)

    def get_object(self, object_id):

        if len(self.objects) == 0:
            self.build_connected_components()

        if object_id in self.objects:
            object = self.objects[object_id]
        else:
            object = None

        return object

    def get_object_centroids(self, object_id):

        object = self.get_object(object_id)

        centroids = np.array([
            self.clusters[cid]["centroid"]
            for cid in object
        ])

        return centroids



# m/sec
def compute_velocity(positions, dt = 0.05):
    # differences between consecutive positions
    diffs = np.diff(positions, axis=0)   # shape: (T-1, 3)

    # velocity vectors
    velocities = diffs / dt              # shape: (T-1, 3)

    velocity = np.mean(velocities, axis=0)

    return velocity

def compute_velocities(accumulator):

    groups = accumulator.get_objects()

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

class Object:

    def __init__(self, id = -1, frame_id = -1, points = None, centroid = None, clusters = None):
        self.id = id
        self.frame_id = frame_id
        self.points = points
        self.centroid = centroid
        self.clusters = clusters
