import numpy as np
from scipy.spatial import cKDTree
import open3d as o3d
from utils.logger_config import setup_console_logger

logger = setup_console_logger()

def print_stats(predicted_class_probabilities, gt_class, threshold = 0.5):
    eps = 1e-8

    y_true = gt_class >= 0.5
    y_pred = predicted_class_probabilities >= threshold

    TP = np.sum(y_pred & y_true)
    TN = np.sum(~y_pred & ~y_true)
    FP = np.sum(y_pred & ~y_true)
    FN = np.sum(~y_pred & y_true)

    total = TP + TN + FP + FN

    accuracy = (TP + TN) / (total + eps)
    recall = TP / (TP + FN + eps)  # TPR
    precision = TP / (TP + FP + eps)  # PPV
    f1 = 2 * precision * recall / (precision + recall + eps)
    specificity = TN / (TN + FP + eps)  # TNR
    fpr = FP / (FP + TN + eps)
    fnr = FN / (FN + TP + eps)
    iou = TP / (TP + FP + FN + eps)

    print(f"threshold        : {threshold}")
    print(f"static points    : {TN + FP}")
    print(f"dynamic points   : {TP + FN}")
    print(f"dynamic ratio    : {(TP + FN) / total:.3f}")
    print()

    print(f"TP: {TP}")
    print(f"TN: {TN}")
    print(f"FP: {FP}")
    print(f"FN: {FN}")
    print()

    print(f"Accuracy         : {accuracy:.3f}")
    print(f"Recall / TPR     : {recall:.3f}")
    print(f"Precision        : {precision:.3f}")
    print(f"F1               : {f1:.3f}")
    print(f"Specificity / TNR: {specificity:.3f}")
    print(f"FPR              : {fpr:.3f}")
    print(f"FNR              : {fnr:.3f}")
    print(f"IoU              : {iou:.3f}")
    print()

    print("Conditional probabilities:")
    print(f"P(true static  | marked static)  : {TN / (TN + FN + eps):.3f}")
    print(f"P(true dynamic | marked static)  : {FN / (TN + FN + eps):.3f}")
    print(f"P(true static  | marked dynamic) : {FP / (TP + FP + eps):.3f}")
    print(f"P(true dynamic | marked dynamic) : {TP / (TP + FP + eps):.3f}")
    print(f"P(marked static  | true static)  : {TN / (TN + FP + eps):.3f}")
    print(f"P(marked dynamic | true static)  : {FP / (TN + FP + eps):.3f}")
    print(f"P(marked static  | true dynamic) : {FN / (TP + FN + eps):.3f}")
    print(f"P(marked dynamic | true dynamic) : {TP / (TP + FN + eps):.3f}")

def get_cloud_idx_mapping(src: np.ndarray, dst: np.ndarray, chunk_size: int = 10_000_000):
    src_xyz = src[:,:3].astype(np.float32)
    dst_xyz = dst[:,:3].astype(np.float32)
    distances = np.empty(src_xyz.shape[0], dtype=np.float32)
    indices = np.empty(src_xyz.shape[0], dtype=np.int32)
    tree = cKDTree(dst_xyz, leafsize=32)

    for a in range(0, src_xyz.shape[0], chunk_size):
        print(f"\rMatching progress: {a}/{src_xyz.shape[0]}", end="", flush=True)
        b = min(a + chunk_size, src_xyz.shape[0])
        d, i = tree.query(src_xyz[a:b], k=1, workers=-1)
        distances[a:b] = d
        indices[a:b] = i
        print(f"\rMatching progress: {b}/{src_xyz.shape[0]}", end="", flush=True)
    print('')
    return distances, indices

def load_pcd_with_binary_labels(file_path):
    """
    Load PCD and reconstruct binary labels from colors.

    Assumes:
    - red   [1, 0, 0]   -> label = 1
    - gray  [0.6, 0.6, 0.6] -> label = 0
    """

    pcd = o3d.io.read_point_cloud(file_path)

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    # initialize labels
    labels = np.zeros(len(points), dtype=int)

    # detect red points (label = 1)
    red_mask = (
        (colors[:, 0] > 0.9) &
        (colors[:, 1] < 0.1) &
        (colors[:, 2] < 0.1)
    )

    labels[red_mask] = 1

    return points, labels

def filter_positive_points(points, labels):
    """
    Keep only points with label == 1

    Returns:
    - filtered_points
    - filtered_labels
    """
    mask = labels == 1

    filtered_points = points[mask]
    filtered_labels = labels[mask]

    return filtered_points, filtered_labels

def load_pcd_with_intensity(file_path):
    """
    Load PCD with intensity using Open3D tensor API
    """

    pcd = o3d.t.io.read_point_cloud(file_path)

    # coordinates
    points = pcd.point["positions"].numpy()

    # intensity -> labels
    if "intensity" not in pcd.point:
        raise ValueError("No 'intensity' field found in PCD")

    intensity = pcd.point["intensity"].numpy().reshape(-1)

    # convert to int labels if needed
    labels = intensity.astype(int)

    print("read points total = ", len(points))
    print("   dynamic points = ", np.sum(labels))

    return points, intensity

def process_dynamic_points():
    parent_dir = "../../data/00/"

    tested_pcd = parent_dir + "global_motion.pcd"
    points, labels = load_pcd_with_binary_labels(tested_pcd)
    tested_points, tested_mask = filter_positive_points(points, labels)

    gt_pcd = parent_dir + "gt_map.pcd"
    gt_points, gt_mask = load_pcd_with_binary_labels(gt_pcd)

    (_, dynamic_to_cloud_idx_map) = get_cloud_idx_mapping(tested_points, gt_points)

    dynamic_mask = np.zeros(gt_points.shape[0])
    dynamic_mask[dynamic_to_cloud_idx_map] = 1

    print(np.array_equal(dynamic_mask, gt_mask))

    print_stats(dynamic_mask, gt_mask)

def process_static_points():

    parent_dir = "../../test/"

    tested_pcd = parent_dir + "erasor_output.pcd"
    pcd = o3d.io.read_point_cloud(tested_pcd)
    tested_points = np.asarray(pcd.points)

    gt_pcd = parent_dir + "gt_cloud.pcd"
    gt_points, gt_mask = load_pcd_with_intensity(gt_pcd)

    (_, static_to_cloud_idx_map) = get_cloud_idx_mapping(tested_points, gt_points)

    dynamic_mask = np.ones(gt_points.shape[0])
    dynamic_mask[static_to_cloud_idx_map] = 0

    print(np.array_equal(dynamic_mask, gt_mask))

    print("np.sum(dynamic_mask)", np.sum(dynamic_mask))
    print("np.sum(gt_mask)", np.sum(gt_mask))

    print_stats(dynamic_mask, gt_mask)

if __name__ == "__main__":

    logger.info("Point Cloud statistic started")

    #process_dynamic_points()
    process_static_points()

    logger.info("Point Cloud statistic finished")