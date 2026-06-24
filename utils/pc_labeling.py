import numpy as np
import open3d as o3d
import argparse
from scipy.spatial import cKDTree
from utils.logger_config import setup_console_logger
from pathlib import Path

logger = setup_console_logger()

def load_points_with_labels(file_path):
    """
    Load point cloud with labels from TXT.
    Format: x y z label
    """
    data = np.loadtxt(file_path)
    points = data[:, :3]
    labels = data[:, 3].astype(int)
    return points, labels


def load_pcd(file_path):
    """
    Load point cloud from PCD file.
    """
    pcd = o3d.io.read_point_cloud(file_path)
    points = np.asarray(pcd.points)
    return points


def transfer_labels(points_A, labels_A, points_B, positive_classes, radius):
    """
    Transfer labels from cloud A to cloud B using radius search.
    """

    tree_B = cKDTree(points_B)
    labels_B = np.zeros(len(points_B), dtype=int)

    positive_classes = set(positive_classes)

    # filter only relevant points
    mask = np.isin(labels_A, list(positive_classes))
    points_A_filtered = points_A[mask]

    for point in points_A_filtered:
        idx = tree_B.query_ball_point(point, radius)
        labels_B[idx] = 1

    return labels_B


def save_pcd_with_intensity(file_path, points, labels):
    """
    Save point cloud with labels stored as intensity field.

    points: (N, 3)
    labels: (N,)
    """

    # create tensor point cloud
    pcd = o3d.t.geometry.PointCloud()

    # set positions
    pcd.point["positions"] = o3d.core.Tensor(
        points,
        dtype=o3d.core.Dtype.Float32
    )

    # set intensity (must be float32 in PCD)
    intensity = labels.astype(np.float32).reshape(-1, 1)

    pcd.point["intensity"] = o3d.core.Tensor(
        intensity,
        dtype=o3d.core.Dtype.Float32
    )

    # save as ASCII (optional)
    o3d.t.io.write_point_cloud(
        file_path,
        pcd,
        write_ascii=True
    )


def labels_to_colors(labels):
    """
    Convert binary labels to RGB colors.
    """
    colors = np.zeros((len(labels), 3))

    colors[labels == 0] = [0.6, 0.6, 0.6]   # gray
    colors[labels == 1] = [1.0, 0.0, 0.0]   # red

    return colors


def save_pcd(file_path, points, labels):
    """
    Save labeled point cloud to PCD with colors.
    """

    colors = labels_to_colors(labels)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.io.write_point_cloud(file_path, pcd, write_ascii=True)


def visualize(points, labels):
    """
    Visualize point cloud with colors.
    """

    colors = labels_to_colors(labels)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([pcd])


if __name__ == "__main__":

    logger.info("Point Cloud labeling started")

    parser = argparse.ArgumentParser(description="Point Cloud labeling")

    parser.add_argument(
        "--parent-dir",
        type=str,
        default="../../data/00/",
        help="Base path for dataset directories"
    )

    parser.add_argument(
        "--labeled-input",
        type=str,
        default="global_map.txt",
        help="labeled input"
    )
    parser.add_argument(
        "--unlabeled-input",
        type=str,
        default="mixed_map.pcd",
        help="unlabeled input (PCD)"
    )

    parser.add_argument(
        "--output-pcd",
        type=str,
        default="gt_map.pcd",
        help="output (PCD)"
    )

    parser.add_argument(
    "--positive_classes",
        type = int,
        nargs = "+",  # ✅ принимает список
        default = [30, 31, 32, 33]
    )


    args = parser.parse_args()

    parent_dir = Path(args.parent_dir)

    file_A = parent_dir /  args.labeled_input    # labeled input
    file_B = parent_dir / args.unlabeled_input   # unlabeled input (PCD)
    output_pcd = parent_dir / args.output_pcd

    positive_classes = args.positive_classes
    radius = 0.5

    # load data
    points_A, labels_A = load_points_with_labels(file_A)
    points_B = load_pcd(file_B)

    # transfer labels
    labels_B = transfer_labels(
        points_A,
        labels_A,
        points_B,
        positive_classes,
        radius
    )

    # save result as PCD
    #save_pcd(output_pcd, points_B, labels_B)

    save_pcd_with_intensity(output_pcd, points_B, labels_B)

    logger.info("Point Cloud labeling finished ✅")

    # optional visualization
    visualize(points_B, labels_B)