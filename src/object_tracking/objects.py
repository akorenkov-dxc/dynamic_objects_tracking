import numpy as np
import logging
import open3d as o3d
from utils import io_clouds as io

from scipy.spatial.distance import cdist

logger = logging.getLogger("pipeline")


class ObjectsAccumulator:

    def __init__(self, threshold = 1.0):
        self.threshold = threshold
        self.points = np.empty((0, 3))
        self.labels = np.empty(0)
        self.frames = []
        self.objects = []
        logger.info("ClusterAccumulator created")

    def cluster_distance_min(self, A, B):
        dists = cdist(A, B)
        return dists.min()

    def cluster_distance(self, c1, c2):
        dist = np.linalg.norm(c1 - c2)
        return dist

    def add_frame(self, points, frame_id):

        self.points = np.vstack([self.points, points])
        self.frames = np.concatenate((self.frames, frame_id))

    def build_objects(self):

        self.labels = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(self.points)).cluster_dbscan(eps=0.8, min_points=10))


    def get_object(self, object_id):

        object_frames = self.frames[self.labels == object_id]
        object_points = self.points[self.labels == object_id]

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

        for object_id in np.unique(self.labels):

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
            if speed_m_s > self.threshold:
                io.log_object(self, object_id)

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

