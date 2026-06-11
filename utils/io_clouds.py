import pathlib
import logging
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

from object_tracking.objects import compute_velocity

logger = logging.getLogger("pipeline")

def get_colors(labels) -> o3d.utility.Vector3dVector:
    # get colors per cluster
    max_label = labels.max()
    colors = plt.get_cmap("tab20")(labels / (max_label + 1))[:, :3]
    # Make noise (if any label = -1) black
    colors[labels == -1] = [0, 0, 0]

    return o3d.utility.Vector3dVector(colors)

def build_global_cloud_motion(accumulator, groups, velocities, velocity_threshold=0.5):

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

    #parent_dir = "../../../data/00/"
    filename = output_dir + "/global_map.txt"

    all_points = []
    all_ids = []

    objects = accumulator.get_objects()

    for i, (id, cluster_ids) in enumerate(objects.items()):

        for cid in cluster_ids:
            if cid not in accumulator.clusters:
                continue

            cluster = accumulator.clusters[cid]
            pts = cluster.get("points")

            if pts is None or len(pts) == 0:
                continue

            all_points.append(pts)

            ids = np.repeat([i], len(pts), axis=0)
            all_ids.append(ids)

    points = np.vstack(all_points)

    ids = np.concatenate(all_ids)

    with open(filename, "w") as f:

        for coord, scalar in zip(points, ids):
            line = f"{coord[0]} {coord[1]} {coord[2]} {scalar}\n"
            f.write(line)


def save_global_map_txt_0(accumulator, output_dir =""):

    output_path = pathlib.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    #parent_dir = "../../../data/00/"
    filename = output_dir + "/global_map.txt"

    objects = accumulator.get_objects()

    with open(filename, "a") as f:

        for object_id, (x, cluster_ids) in enumerate(objects.items()):

            for cid in cluster_ids:
                if cid not in accumulator.clusters:
                    continue

                cluster = accumulator.clusters[cid]
                pts = cluster.get("points")

                if pts is None or len(pts) == 0:
                    continue

                ids = np.repeat(x, len(pts), axis=0)

                for coord, scalar in zip(pts, ids):
                    line = f"{coord[0]} {coord[1]} {coord[2]} {scalar}\n"
                    f.write(line)

def log_objects(accumulator):

    objects = accumulator.get_objects()

    for object_id, (x, cluster_ids) in enumerate(objects.items()):

        for cid in cluster_ids:
            cluster = accumulator.clusters[cid]
            id = cluster.get("id")
            frame = cluster.get("frame_id")
            centroid  = cluster.get("centroid")
            logger.debug(f"Object {object_id} {x}: cid = {cid} frame = {frame} id = {id} centroid = {centroid} ")


def log_object(accumulator, object_id):

    print(" object_id = ", object_id)

    if object_id not in accumulator.objects.keys():
        logger.warning(f"Object {object_id} not found")
        return

    logger.info(f"Centroids for object {object_id}:")

    object = accumulator.get_object(object_id)

    logger.info("object = " + str(object))

    centroids = accumulator.get_object_centroids(object_id)

    logger.info("centroids = " + str(centroids))

    #velocity = compute_velocity(centroids)

    # differences between consecutive positions
    diffs = np.diff(centroids, axis=0)   # shape: (T-1, 3)

    logger.info("diffs = " + str(diffs))

    # velocity vectors
    velocities = diffs / 0.05              # shape: (T-1, 3)

    logger.info("velocities = " + str(velocities))

    velocity = np.mean(velocities, axis=0)

    logger.info("velocity = " + str(velocity))

    logger.info("object = " + str(object_id))
    logger.info("velocity = " + str(velocity))

    for centroid in centroids:
        logger.info(str(centroid))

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