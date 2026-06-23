import numpy as np
import logging
from scipy.spatial import cKDTree
from collections import defaultdict
from utils.io_clouds import save_full_state_to_txt, save_object_clusters_to_pcd, save_centroids_to_txt, log_object

logger = logging.getLogger("pipeline")


# ==========================
# Union-Find
# ==========================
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


# ==========================
# Main tracker
# ==========================
class ObjectsAccumulator:

    def __init__(
        self,
        max_velocity=35.0,
        frequency=15,
        min_valid_points=10,
        max_frame_gap=3
    ):
        self.threshold = max_velocity / frequency
        self.min_valid_points = min_valid_points
        self.max_frame_gap = max_frame_gap

        self.points = np.empty((0, 3))
        self.labels = np.empty(0, dtype=int)
        self.frames = np.empty(0, dtype=int)
        self.clusters = {}

        self.object_labels = np.empty(0, dtype=int)
        self.objects = []
        self.object_tracks = {}

        logger.info("ObjectsAccumulator initialized")

    # ==========================
    # CLUSTER EXTRACTION
    # ==========================
    @staticmethod
    def spatial_median(points, eps=1e-5, max_iter=50):

        x = points.mean(axis=0)

        for _ in range(max_iter):

            distances = np.linalg.norm(points - x, axis=1)

            if np.any(distances < eps):
                return x

            weights = 1 / np.maximum(distances, eps)
            x_new = np.sum(points * weights[:, None], axis=0) / weights.sum()

            if np.linalg.norm(x - x_new) < eps:
                return x_new

            x = x_new

        return x  # fallback

    @staticmethod
    def extract_clusters(points, labels, frames, min_points):
        clusters = defaultdict(list)

        for i in range(len(points)):
            key = (int(frames[i]), int(labels[i]))
            clusters[key].append(points[i])

        result = {}

        for key, pts in clusters.items():
            pts = np.array(pts)

            if len(pts) < min_points:
                continue

            result[key] = {
                "points": pts,
                "centroid": pts.mean(axis=0),
                #"centroid": ObjectsAccumulator.spatial_median(pts),
                "frame": key[0]
            }

        return result

    # ==========================
    # DISTANCE
    # ==========================
    @staticmethod
    def cluster_distance(c1, c2, method="centroid"):

        if method == "centroid":
            return np.linalg.norm(c1["centroid"] - c2["centroid"])

        elif method == "min":
            # ✅ KDTree вместо O(N^2)
            tree = cKDTree(c1["points"])
            d, _ = tree.query(c2["points"])
            return d.min()

        else:
            raise ValueError("Unknown method")

    # ==========================
    # MATCHING
    # ==========================
    @staticmethod
    def match_frames(clusters, threshold, max_frame_gap, dist_method):

        uf = UnionFind()

        frame_clusters = defaultdict(list)

        for key, c in clusters.items():
            frame_clusters[c["frame"]].append((key, c))
            uf.add(key)

        frames_sorted = sorted(frame_clusters.keys())

        # ✅ теперь учитываем gap
        for i in range(len(frames_sorted)):
            for j in range(i + 1, len(frames_sorted)):

                f1 = frames_sorted[i]
                f2 = frames_sorted[j]

                gap = f2 - f1

                # ✅ ограничение по gap
                if gap <= 0 or gap > max_frame_gap:
                    break  # ✅ дальше только больше gap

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

                dist12, idx12 = tree2.query(centroids1)
                dist21, idx21 = tree1.query(centroids2)

                dist12 = np.atleast_1d(dist12)
                idx12 = np.atleast_1d(idx12)
                dist21 = np.atleast_1d(dist21)
                idx21 = np.atleast_1d(idx21)

                used_2 = set()  # защита many-to-one

                for i1, (d, j2) in enumerate(zip(dist12, idx12)):

                    # ✅ масштабируем threshold по gap
                    if d > threshold * gap:
                        continue

                    # mutual NN
                    if idx21[j2] != i1:
                        continue

                    if j2 in used_2:
                        continue

                    key1 = c1_ids[i1]
                    key2 = c2_ids[j2]

                    # дополнительная проверка
                    if dist_method != "centroid":
                        d2 = ObjectsAccumulator.cluster_distance(c1[i1], c2[j2], dist_method)
                        if d2 > threshold * gap:
                            continue

                    uf.union(key1, key2)
                    used_2.add(j2)

        return uf

    # ==========================
    # COMPONENT EXTRACTION
    # ==========================
    @staticmethod
    def extract_components(uf, clusters):

        components = defaultdict(list)

        for key in clusters.keys():
            root = uf.find(key)
            components[root].append(key)

        return list(components.values())

    # ==========================
    # LABEL ASSIGNMENT (FAST)
    # ==========================
    @staticmethod
    def assign_objects(points, labels, frames, components):

        object_labels = -np.ones(len(points), dtype=int)

        cluster_to_obj = {}
        for obj_id, comp in enumerate(components):
            for key in comp:
                cluster_to_obj[key] = obj_id

        # ✅ ускорение через индекс
        index = defaultdict(list)
        for i in range(len(points)):
            key = (int(frames[i]), int(labels[i]))
            index[key].append(i)

        for key, obj_id in cluster_to_obj.items():
            for i in index[key]:
                object_labels[i] = obj_id

        return object_labels

    # ==========================
    # BUILD OBJECTS
    # ==========================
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

        self.clusters = clusters

        uf = self.match_frames(
            clusters,
            self.threshold,
            self.max_frame_gap,
            dist_method
        )

        components = self.extract_components(uf, clusters)

        self.object_labels = self.assign_objects(
            self.points,
            self.labels,
            self.frames,
            components
        )

        self.objects = components

        logger.info(f"Objects detected: {len(components)}")

        # ✅ build tracks
        self.object_tracks = {}
        for obj_id, comp in enumerate(components):
            self.object_tracks[obj_id] = sorted(
                [clusters[key] for key in comp],
                key=lambda x: x["frame"]
            )

        # save_full_state_to_txt(self,"saved_clusters.txt", [22,8,12,23,14,20,17,13,15,11,9,2,7,19,5,3,1,25,41])
        # save_centroids_to_txt(self, "saved_centroids.txt", [22, 8, 12, 23, 14, 20, 17, 13, 15, 11, 9, 2, 7, 19, 5, 3, 1, 25, 41])
        save_full_state_to_txt(self,"saved_clusters.txt")
        save_centroids_to_txt(self, "saved_centroids.txt")
        #save_object_clusters_to_pcd(self,"saved_clusters.pcd", [22,8,12,23,14,20,17,13,15,11,9,2,7,19,5,3,1,25,41])

        return self.object_labels

    # ==========================
    # ADD FRAME
    # ==========================
    def add_frame(self, points, labels, frame_id):

        if len(points) == 0:
            return

        self.points = np.vstack((self.points, points))
        self.labels = np.concatenate((self.labels, labels))

        frame_ids = np.full(len(points), frame_id, dtype=int)
        self.frames = np.concatenate((self.frames, frame_ids))

    def get_object(self, object_id):

        mask = self.object_labels == object_id

        object_frames = self.frames[mask]
        object_points = self.points[mask]

        centroids = np.empty((0, 3))
        obj = {
            "id": object_id,
            "points": object_points,
            "frames": object_frames,
            "centroids": centroids
        }

        frames = np.array(obj["frames"])
        points = obj["points"]

        for frame_id in np.unique(frames):
            pts = points[frames == frame_id]
            centroid = np.mean(pts, axis=0)
            centroids = np.vstack((centroids, centroid))

        obj["centroids"] = centroids

        return obj

    def compute_velocities(self):

        objects_descriptions = []

        for object_id in np.unique(self.object_labels):

            if (object_id < 0 ): # noised object
                continue

            obj = self.get_object(object_id)
            centroids = obj["centroids"]
            velocity, norm = compute_velocity(centroids)
            speed = np.linalg.norm(velocity)
            is_dynamic = self.is_dynamic(speed, norm)
            object_description = {
                "object_id": object_id,
                "frames": obj["centroids"].shape[0],
                "points": obj["points"].shape[0],
                "position": centroids[-1],
                "velocity": velocity,
                "speed": speed  ,
                "norm": norm,
                "is_dynamic": is_dynamic
            }

            objects_descriptions.append(object_description)

        self.objects = objects_descriptions

        # sort objects by velocity
        sorted_velocities = sorted(
            objects_descriptions,
            key=lambda x: x["speed"],
            reverse=True
        )

        for v in sorted_velocities:
            object_id = v["object_id"]
            speed_m_s = v["speed"]
            if speed_m_s > 0.5 * self.threshold or v["is_dynamic"]:
                log_object(self, object_id)

    def is_dynamic(self, speed, reliability, threshold = 1.0):
        is_dynamic = False
        if speed > threshold and reliability < 40:
            is_dynamic = True
        return is_dynamic

    def is_object_dynamic(self, id):
        dynamic = self.objects[id]["is_dynamic"]
        return dynamic


def compute_norms_and_filter(a):
    b = np.linalg.norm(a, axis=1)

    # IQR filtering
    q1 = np.percentile(b, 15)
    q3 = np.percentile(b, 85)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask = (b >= lower) & (b <= upper)

    return a[mask]
#    return a

# # m/sec
def compute_velocity(positions, frequency = 15):

    dt =  1 / frequency

    if (positions.shape[0] < 15):
        return np.zeros((3)), 0.0

    # differences between consecutive positions
    diffs = np.diff(positions, axis=0)   # shape: (T-1, 3)

    filtered_diffs = compute_norms_and_filter(diffs)

    #print(type(filtered_diffs))

    # logger.info(str(positions))
    # logger.info(str(diffs))

    # velocity vectors
    velocities = filtered_diffs / dt              # shape: (T-1, 3)

    velocity = np.mean(velocities, axis=0)

    # velocities: shape (N, 3)
    cov_matrix = np.cov(velocities, rowvar=False)

    # Frobenius norm
    norm = np.linalg.norm(cov_matrix)

    return velocity, norm
