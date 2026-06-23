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

    labels = accumulator.object_labels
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
    labels = accumulator.object_labels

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
            
#===========================================
def save_full_state_to_txt(accumulator, filename, object_ids=None):
    """
    Сохраняет состояние:
    x y z label frame object_id

    :param filename: путь к файлу
    :param object_ids: список object_id (если None — сохраняем всё)
    """

    if len(accumulator.points) == 0:
        logger.warning("No data to save")
        return

    if accumulator.object_labels is None or len(accumulator.object_labels) == 0:
        raise RuntimeError("Run build_objects() before saving")

    # ✅ маска валидных объектов
    mask = accumulator.object_labels != -1

    if object_ids is not None:
        object_ids = set(object_ids)
        mask &= np.isin(accumulator.object_labels, list(object_ids))

    # ✅ применяем фильтр
    points = accumulator.points[mask]
    labels = accumulator.labels[mask]
    frames = accumulator.frames[mask]
    object_labels = accumulator.object_labels[mask]

    if len(points) == 0:
        logger.warning("No points match selected object_ids")
        return

    data = np.hstack((
        points,
        labels.reshape(-1, 1),
        frames.reshape(-1, 1),
        object_labels.reshape(-1, 1)
    ))

    np.savetxt(filename, data, fmt="%.6f %.6f %.6f %d %d %d")

    logger.info(f"Saved {len(data)} points to {filename}")

def load_full_state_from_txt(accumulator, filename, reset=True):
    """
    Загружает:
    x y z label frame object_id
    """

    data = np.loadtxt(filename)

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if data.shape[1] != 6:
        raise ValueError("Expected format: x y z label frame object_id")

    points = data[:, :3].astype(np.float32)
    labels = data[:, 3].astype(int)
    frames = data[:, 4].astype(int)
    object_labels = data[:, 5].astype(int)

    if reset:
        accumulator.points = points
        accumulator.labels = labels
        accumulator.frames = frames
        accumulator.object_labels = object_labels
    else:
        accumulator.points = np.vstack((accumulator.points, points))
        accumulator.labels = np.concatenate((accumulator.labels, labels))
        accumulator.frames = np.concatenate((accumulator.frames, frames))
        accumulator.object_labels = np.concatenate((accumulator.object_labels, object_labels))

    logger.info(f"Loaded {len(points)} points from {filename}")

def save_object_clusters_to_pcd(self, filename, object_ids=None):
    """
    Сохраняет кластеры выбранных объектов в PCD:
    x y z rgb

    Каждый кластер имеет уникальный цвет
    """

    if not self.objects:
        raise RuntimeError("Call build_objects() first")

    # какие объекты берем
    if object_ids is None:
        selected_objects = set(range(len(self.objects)))
    else:
        selected_objects = set(object_ids)

    cluster_to_id = {}
    cluster_id = 0
    selected_keys = set()

    # собираем кластеры
    for obj_id, comp in enumerate(self.objects):
        if obj_id not in selected_objects:
            continue

        for key in comp:
            cluster_to_id[key] = cluster_id
            selected_keys.add(key)
            cluster_id += 1

    if cluster_id == 0:
        logger.warning("No clusters to save")
        return

    # ✅ генерируем цвета
    rng = np.random.default_rng(42)
    colors = rng.integers(0, 255, size=(cluster_id, 3), dtype=np.uint8)

    # ✅ сбор данных
    xyz = []
    rgb = []

    for i in range(len(self.points)):
        key = (int(self.frames[i]), int(self.labels[i]))

        if key not in selected_keys:
            continue

        cid = cluster_to_id[key]

        x, y, z = self.points[i]
        r, g, b = colors[cid]

        # PCD использует packed float RGB
        rgb_packed = (int(r) << 16) | (int(g) << 8) | int(b)

        xyz.append([x, y, z])
        rgb.append(rgb_packed)

    xyz = np.array(xyz, dtype=np.float32)
    rgb = np.array(rgb, dtype=np.uint32)

    n = len(xyz)

    # ✅ запись PCD
    with open(filename, "w") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file\n")
        f.write("VERSION 0.7\n")
        f.write("FIELDS x y z rgb\n")
        f.write("SIZE 4 4 4 4\n")
        f.write("TYPE F F F U\n")
        f.write("COUNT 1 1 1 1\n")
        f.write(f"WIDTH {n}\n")
        f.write("HEIGHT 1\n")
        f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
        f.write(f"POINTS {n}\n")
        f.write("DATA ascii\n")

        for i in range(n):
            f.write(f"{xyz[i, 0]} {xyz[i, 1]} {xyz[i, 2]} {rgb[i]}\n")

    logger.info(f"Saved {n} points from {cluster_id} clusters to {filename}")

def save_centroids_to_txt(accumulator, filename, object_ids=None):

    if not hasattr(accumulator, "clusters"):
        raise RuntimeError("Run build_objects() first.")

    clusters = accumulator.clusters
    components = accumulator.objects

    # ✅ строим mapping cluster → object_id
    cluster_to_obj = {}

    for obj_id, comp in enumerate(components):
        for key in comp:
            cluster_to_obj[key] = obj_id

    if object_ids is not None:
        object_ids = set(object_ids)

    rows = []

    for key, c in clusters.items():

        # ✅ только те кластеры, которые попали в объекты
        if key not in cluster_to_obj:
            continue

        obj_id = cluster_to_obj[key]

        if object_ids is not None and obj_id not in object_ids:
            continue

        centroid = c["centroid"]
        frame = c["frame"]

        rows.append([
            centroid[0],
            centroid[1],
            centroid[2],
            frame,
            key[1],   # label
            obj_id
        ])

    if len(rows) == 0:
        logger.warning("No centroids to save")
        return

    rows = np.array(rows)

    data = np.column_stack([
        rows[:, 0],
        rows[:, 1],
        rows[:, 2],
        rows[:, 3].astype(int),
        rows[:, 4].astype(int),
        rows[:, 5].astype(int),
    ])

    # ✅ сортировка: frame → object → label
    order = np.lexsort((data[:, 4], data[:, 5], data[:, 3]))
    data = data[order]

    np.savetxt(
        filename,
        data,
        fmt="%.6f %.6f %.6f %d %d %d"
    )

    logger.info(f"Saved {len(data)} centroids to {filename}")
