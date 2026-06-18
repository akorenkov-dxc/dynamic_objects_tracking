import numpy as np
import logging
from scipy.spatial import cKDTree

logger = logging.getLogger("pipeline")

class UnionFind:
    def __init__(self):
        self.parent = {}

    def add(self, x):
        if x not in self.parent:
            self.parent[x] = x

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        self.add(a)
        self.add(b)
        self.parent[self.find(a)] = self.find(b)

class ObjectsAccumulator:

    def __init__(self, max_velocity = 10.0, frequency = 15,  min_valid_points=10):
        self.threshold = max_velocity / frequency
        self.min_valid_points = min_valid_points
        self.points = np.empty((0, 3))
        self.labels = np.empty(0, dtype=int)
        self.frames = np.empty(0, dtype=int)
        self.object_labels = np.empty(0, dtype=int)
        self.objects = []
        logger.info("ClusterAccumulator created")

    @staticmethod
    def extract_clusters(points, labels, frames, min_points):
        clusters = {}

        for i in range(len(points)):
            key = (int(frames[i]), int(labels[i]))

            clusters.setdefault(key, []).append(points[i])

        # финализация
        result = {}

        for key, pts in clusters.items():
            pts = np.array(pts)

            if len(pts) < min_points:
                continue  # ✅ фильтр

            result[key] = {
                "points": pts,
                "centroid": pts.mean(axis=0),
                "frame": key[0]
            }

        return result

    @staticmethod
    def cluster_distance(c1, c2, method="centroid"):

        if method == "centroid":
            return np.linalg.norm(c1["centroid"] - c2["centroid"])

        elif method == "min":
            d = np.linalg.norm(
                c1["points"][:, None] - c2["points"][None, :],
                axis=2
            )
            return d.min()

        else:
            raise ValueError("Unknown method")

    @staticmethod
    def match_frames(clusters, threshold, dist_method="centroid"):

        uf = UnionFind()

        # группировка по фреймам
        frame_clusters = {}
        for key, c in clusters.items():
            frame_clusters.setdefault(c["frame"], []).append((key, c))
            uf.add(key)  # ✅ важно!

        frames_sorted = sorted(frame_clusters.keys())

        # проход по парам
        for i in range(len(frames_sorted) - 1):

            f1 = frames_sorted[i]
            f2 = frames_sorted[i + 1]

            group1 = frame_clusters[f1]
            group2 = frame_clusters[f2]

            if not group1 or not group2:
                continue

            c1_ids, c1 = zip(*group1)
            c2_ids, c2 = zip(*group2)

            centroids1 = np.array([c["centroid"] for c in c1])
            centroids2 = np.array([c["centroid"] for c in c2])

            tree2 = cKDTree(centroids2)
            tree1 = cKDTree(centroids1)

            # ближайшие соседи
            dist12, idx12 = tree2.query(centroids1)
            dist12 = np.atleast_1d(dist12)
            idx12 = np.atleast_1d(idx12)
            dist21, idx21 = tree1.query(centroids2)
            dist21 = np.atleast_1d(dist21)
            idx21 = np.atleast_1d(idx21)

            for i1, (d, j) in enumerate(zip(dist12, idx12)):

                if d > threshold:
                    continue

                # ✅ mutual check
                if idx21[j] != i1:
                    continue

                key1 = c1_ids[i1]
                key2 = c2_ids[j]

                # дополнительная проверка расстояния (если не centroid)
                if dist_method != "centroid":

                    if len(c1[i1]["points"]) > 1000 or len(c2[j]["points"]) > 1000:
                        raise RuntimeError("cluster_distance 'min' is too slow for large clusters")

                    d = ObjectsAccumulator.cluster_distance(c1[i1], c2[j], dist_method)
                    if d > threshold:
                        continue

                # ✅ объединение
                uf.union(key1, key2)

        return uf

    @staticmethod
    def extract_components(uf, clusters):

        components = {}

        for key in clusters.keys():
            root = uf.find(key)
            components.setdefault(root, []).append(key)

        return list(components.values())

    @staticmethod
    def assign_objects(points, labels, frames, components):

        object_labels = -np.ones(len(points), dtype=int)

        cluster_to_obj = {}

        for obj_id, comp in enumerate(components):
            for key in comp:
                cluster_to_obj[key] = obj_id

        for i in range(len(points)):
            key = (int(frames[i]), int(labels[i]))

            if key in cluster_to_obj:
                object_labels[i] = cluster_to_obj[key]

        return object_labels

    def build_objects(self, dist_method="centroid"):

        if len(self.points) == 0:
            self.object_labels = np.empty(0, dtype=int)
            return self.object_labels

        clusters = self.extract_clusters(
            self.points,
            self.labels,
            self.frames,
            self.min_valid_points
        )

        uf = self.match_frames(
            clusters,
            self.threshold,
            dist_method
        )

        components = self.extract_components(uf, clusters)

        object_labels = self.assign_objects(
            self.points,
            self.labels,
            self.frames,
            components
        )

        self.objects = components

        self.object_labels = object_labels

        logger.info(f"Objects detected: {len(components)}")


    def add_frame(self, points, labels, frame_id):

        if len(points) == 0:
            return

        # добавляем точки
        self.points = np.vstack((self.points, points))

        # добавляем labels
        self.labels = np.concatenate((self.labels, labels))

        # добавляем frame_id для каждой точки
        frame_ids = np.full(len(points), frame_id, dtype=int)
        self.frames = np.concatenate((self.frames, frame_ids))


