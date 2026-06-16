
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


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

def evaluate_erasor(erasor_points, gt_points, threshold):
    """
    For each GT point:
    - if close to ERASOR cloud -> static (0)
    - if far -> removed -> dynamic (1)
    """

    tree = cKDTree(erasor_points)
    distances, _ = tree.query(gt_points, k=1)

    pred_mask = (distances > threshold).astype(int)

    return pred_mask



def print_stats(predicted_class_probabilities, gt_class, threshold = 0.5):
    eps = 1e-8

    y_true = gt_class >= 0.5
    y_pred = predicted_class_probabilities >= threshold

    print(f"Exact match: {np.mean(y_true == y_pred):.3f}")

    TP = np.sum(y_pred & y_true)
    TN = np.sum(~y_pred & ~y_true)
    FP = np.sum(y_pred & ~y_true)
    FN = np.sum(~y_pred & y_true)

    total = TP + TN + FP + FN

    accuracy = (TP + TN) / (total + eps)
    recall = TP / (TP + FN + eps)
    precision = TP / (TP + FP + eps)
    f1 = 2 * precision * recall / (precision + recall + eps)
    specificity = TN / (TN + FP + eps)
    fpr = FP / (FP + TN + eps)
    fnr = FN / (FN + TP + eps)
    iou = TP / (TP + FP + FN + eps)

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


# ===== MAIN =====

if __name__ == "__main__":

    parent_dir = "../../test/"

    erasor_file = parent_dir + "erasor_output.pcd"
    gt_file = parent_dir + "gt_cloud.pcd"

    threshold = 0.2  # <-- tune this!

    print("Loading clouds...")

    erasor_points = load_pcd(erasor_file)
    gt_points, gt_mask = load_pcd_with_intensity(gt_file)

    print("Computing prediction...")

    pred_mask = evaluate_erasor(
        erasor_points,
        gt_points,
        threshold
    )

    print("Evaluating...")

    print_stats(pred_mask, gt_mask, threshold=0.5)
