import pathlib
import logging
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

logger = logging.getLogger("pipeline")

def get_colors(labels) -> o3d.utility.Vector3dVector:
    # get colors per cluster
    max_label = labels.max()
    colors = plt.get_cmap("tab20")(labels / (max_label + 1))[:, :3]
    # Make noise (if any label = -1) black
    colors[labels == -1] = [0, 0, 0]

    return o3d.utility.Vector3dVector(colors)

def build_global_cloud_motion(accumulator):

    labels = accumulator.labels
    colors = []

    for label in labels:
        if label == -1:
            color = np.array([0, 0, 0])
        elif accumulator.is_object_dynamic(label):
            color = np.array([1.0, 0.0, 0.0])
        else:
            color = np.array([0.0, 1.0, 0.0])
        colors.append(color)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(accumulator.points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd

def build_global_cloud_static(accumulator):

    points = accumulator.points
    labels = np.asarray(accumulator.labels)

    # mask: только НЕ динамические
    static_mask = np.array([
        accumulator.is_object_dynamic(l) for l in labels
    ])

    static_points = points[static_mask]

    # цвет (зелёный)
    colors = np.tile([0.0, 1.0, 0.0], (len(static_points), 1))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(static_points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def save_pcd(points, labels, path):
    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # Assign colors
    pcd.colors = get_colors(labels)

    # =========================
    # Save as ASCII PCD
    # =========================

    o3d.io.write_point_cloud(path, pcd, write_ascii=True)

def create_colored_point_cloud(points, labels):

    # create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    # allocate colors
    colors = np.zeros((len(points), 3))

    # unique labels
    unique_labels = np.unique(labels)

    # assign color per label
    for label in unique_labels:

        if label == -1:
            # noise → black
            color = np.array([0, 0, 0])
        else:
            # random color
            color = np.random.rand(3)

        mask = (labels == label)
        colors[mask] = color

    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def build_global_cloud(accumulator):

    all_points = []
    all_colors = []

    groups = accumulator.get_objects()

    for i, (_, cluster_ids) in enumerate(groups.items()):

        # deterministic color per component
        rng = np.random.default_rng(seed=cluster_ids)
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


def save_global_map_txt(accumulator, output_dir =""):

    output_path = pathlib.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    filename = output_dir + "/global_map.txt"

    points = accumulator.points
    labels = accumulator.labels

    with open(filename, "w") as f:

        for coord, scalar in zip(points, labels):
            line = f"{coord[0]} {coord[1]} {coord[2]} {scalar}\n"
            f.write(line)

def log_objects(accumulator):

    for object_id, (x, cluster_ids) in enumerate(objects.items()):

        for cid in cluster_ids:
            cluster = accumulator.clusters[cid]
            id = cluster.get("id")
            frame = cluster.get("frame_id")
            centroid  = cluster.get("centroid")
            logger.debug(f"Object {object_id} {x}: cid = {cid} frame = {frame} id = {id} centroid = {centroid} ")


def log_object(accumulator, object_id):

    obj =  accumulator.objects[object_id]
    object_id = obj["object_id"]
    frames = obj["frames"]
    points = obj["points"]
    position = obj["position"]
    position_str = ", ".join(f"{p:5.2f}" for p in position)
    velocity = obj["velocity"]
    velocity_str = ", ".join(f"{v:5.2f}" for v in velocity)
    speed_m_s = obj["speed"]
    speed_km_h = speed_m_s * 3.6
    norm = obj["norm"]
    dynamic = obj["is_dynamic"]

    logger.debug(
        f"Object # {object_id:2d} | "
        f"frames={frames:2d} | "
        f"points={points:4d} | "
        f"position=[{position_str}] | "
        f"velocity=[{velocity_str}] | "
        f"speed = {speed_m_s:4.2f} m/s ({speed_km_h:4.2f} km/h) | "
        f"norm={norm:5.2f} | "
        f"is_dynamic={dynamic}"
    )

    # logger.info(f"Centroids::")
    # for i, centroid in enumerate(obj["centroids"]):
    #     logger.info(f"#{i} {centroid}")

def log_objects_centroid_distance(accumulator, object_id1, object_id2):

    distance = accumulator.get_objects_centroid_distance(object_id1, object_id2)

    logger.debug(f"Object {object_id1}-{object_id2} distance = {distance}")

def log_objects_min_distance(accumulator, object_id1, object_id2):

    distance = accumulator.get_objects_min_distance(object_id1, object_id2)

    logger.debug(f"Object {object_id1}-{object_id2} distance = {distance}")


def log_object_distances(accumulator):
    objects = accumulator.get_objects()

    for object_id1, (x1, cluster_ids1) in enumerate(objects.items()):
        for object_id2, (x2, cluster_ids2) in enumerate(objects.items()):
            distance = accumulator.get_object_centroid_distance(x1, x2)
            logger.debug(f"Object {object_id1}-{object_id2} distance = {distance}")

def log_object_min_distances(accumulator):
    objects = accumulator.get_objects()

    for object_id1, (x1, cluster_ids1) in enumerate(objects.items()):
        for object_id2, (x2, cluster_ids2) in enumerate(objects.items()):
            distance = accumulator.get_object_centroid_distance(x1, x2)
            logger.debug(f"Object {object_id1}-{object_id2} distance = {distance}")