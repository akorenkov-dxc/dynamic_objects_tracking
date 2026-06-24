import numpy as np
import open3d as o3d
import argparse

from scipy.spatial import cKDTree
from pathlib import Path

# ===== LOADERS =====

def load_pcd(file_path):
    pcd = o3d.io.read_point_cloud(file_path)
    return np.asarray(pcd.points)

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

def load_pcd_with_binary_labels(file_path):
    """
    Load PCD and decode labels from colors:
    red -> 1 (dynamic)
    other -> 0 (static)
    """
    pcd = o3d.io.read_point_cloud(file_path)

    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)

    labels = np.zeros(len(points), dtype=int)

    red = (
        (colors[:, 0] > 0.9) &
        (colors[:, 1] < 0.1) &
        (colors[:, 2] < 0.1)
    )

    labels[red] = 1

    return points, labels


# ===== CORE =====
#  testing_points MUST be only DYNAMIC!!!
def evaluate_statistic(dynamic_points, gt_points, threshold, testing_dynamic_points = True):

    tree = cKDTree(dynamic_points)
    distances, _ = tree.query(gt_points, k=1)

    if testing_dynamic_points:
        """
        For each GT point:
        - if close to TESTING cloud -> dynamic (1)
        - if far -> removed -> static (0)
        """
        pred_mask = (distances < threshold).astype(int)
    else:
        """
        For each GT point:
        - if close to TESTING cloud -> static (0)
        - if far -> removed -> dynamic (1)
        """
        pred_mask = (distances > threshold).astype(int)

    return pred_mask


def visualize_errors(points, pred_mask, gt_mask):
    """
    Visualize FP / FN / TP / TN in point cloud.

    Colors:
    - TP: green
    - TN: gray
    - FP: yellow
    - FN: blue
    """

    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    colors = np.zeros((len(points), 3))

    # masks
    tp = (pred == 1) & (gt == 1)
    tn = (pred == 0) & (gt == 0)
    fp = (pred == 1) & (gt == 0)
    fn = (pred == 0) & (gt == 1)

    # assign colors
    colors[tp] = [0, 1, 0]      # green
    colors[tn] = [0.5, 0.5, 0.5]  # gray
    colors[fp] = [1, 1, 0]      # yellow
    colors[fn] = [0, 0, 1]      # blue

    # create point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([pcd])

    return pcd


def print_stats(predicted_class_probabilities, gt_class, threshold = 0.5):
    eps = 1e-8

    y_true = gt_class >= 0.5
    y_pred = predicted_class_probabilities >= threshold

    assert len(y_true) == len(y_pred)

    print(f"Exact match: {np.mean(y_true == y_pred):.3f}")

    TP = np.sum((y_pred == 1) & (y_true == 1))
    TN = np.sum((y_pred == 0) & (y_true == 0))
    FP = np.sum((y_pred == 1) & (y_true == 0))
    FN = np.sum((y_pred == 0) & (y_true == 1))

    total = TP + TN + FP + FN

    accuracy = (TP + TN) / (total + eps)
    recall = TP / (TP + FN + eps)
    precision = TP / (TP + FP + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    specificity = TN / (TN + FP + eps)
    fpr = FP / (FP + TN + eps)
    fnr = FN / (FN + TP + eps)
    iou = TP / (TP + FP + FN + eps)

    print("\n=== SUMMARY ===")

    print(f"\nthreshold        : {threshold}")
    print(f"static points    : {TN + FP}")
    print(f"dynamic points   : {TP + FN}")
    print(f"dynamic ratio    : {(TP + FN) / (total + eps):.3f}")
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


# ===== MAIN =====
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Statistics")

    parser.add_argument(
        "--parent-dir",
        type=str,
        default="../../test/loxo/",
        help="Base path for dataset directories"
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default="dynamic_map.pcd",
        help="Test File"
    )
    parser.add_argument(
        "--ground-truth-file",
        type=str,
        default="gt_map.pcd",
        help="Ground Truth File"
    )

    parser.add_argument(
        "--dynamic-map-testing-file",
        type=bool,
        default=True,
        help="Type of testing file: static or dynamic points"
    )

    args = parser.parse_args()
    #============= KITTI ============
    #parent_dir = "../../test/kitti/"
    #gt_file = parent_dir + "gt_cloud.pcd"
    #test_file = parent_dir + "erasor_output.pcd"
    #test_file = parent_dir + "dufomap_output.pcd"
    #test_file = parent_dir + "octomapfg_output.pcd"
    #test_file = parent_dir + "beautymap_output.pcd"
    #test_file = parent_dir + "dynablox_output.pcd"
    # ============= LOXO ============
    parent_dir = Path(args.parent_dir)
    test_file = parent_dir / Path(args.test_file)
    gt_file = parent_dir / Path(args.ground_truth_file)
    testing_dynamic_file = args.dynamic_map_testing_file

    threshold = 0.2  # <-- tune this!

    print("Loading clouds...")

    testing_points = load_pcd(test_file)
    gt_points, gt_mask = load_pcd_with_intensity(gt_file)

    print("Computing prediction...")

    # The last parameter must be consistent with test_file: it contains only static or dynamic points.
    # True: dynamic points; False: static points
    pred_mask = evaluate_statistic(testing_points, gt_points, threshold, testing_dynamic_file)

    print("Evaluating...")

    print_stats(pred_mask, gt_mask, threshold=0.5)

    statistic = visualize_errors(gt_points, pred_mask, gt_mask)

    output_pcd = parent_dir / "statistics.pcd"

    o3d.io.write_point_cloud(output_pcd, statistic, write_ascii=True)
