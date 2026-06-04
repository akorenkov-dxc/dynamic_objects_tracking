import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt

def get_colors(labels) -> o3d.utility.Vector3dVector:
    # get colors per cluster
    max_label = labels.max()
    colors = plt.get_cmap("tab20")(labels / (max_label + 1))[:, :3]
    # Make noise (if any label = -1) black
    colors[labels == -1] = [0, 0, 0]

    return o3d.utility.Vector3dVector(colors)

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

def build_global_cloud(accumulator):
    all_points = []
    all_colors = []

    groups = accumulator.get_objects()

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

def save_tst(accumulator):

    all_points = []
    all_ids = []

    objects = accumulator.get_objects()

    for object_id, (_, cluster_ids) in enumerate(objects.items()):

        for cid in cluster_ids:
            if cid not in accumulator.clusters:
                continue

            cluster = accumulator.clusters[cid]
            pts = cluster.get("points")

            if pts is None or len(pts) == 0:
                continue

            all_points.append(pts)

            ids = np.repeat(object_id, len(pts), axis=0)
            all_ids.append(ids)

    return all_points, all_ids
