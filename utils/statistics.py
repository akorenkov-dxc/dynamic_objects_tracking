import numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
import pcl

import open3d as o3d
import matplotlib.pyplot as plt
# static can be ignored, since you already have dynamic
# static_clouds_files = sorted(Path('static_clouds_folder/').glob('*.pcd'))

def print_stats(predicted_class_probabilities, gt_class, threshold):
    y_true = gt_class >= 0.5
    y_pred = predicted_class_probabilities >= threshold

    TP = np.sum(y_pred & y_true)
    TN = np.sum(~y_pred & ~y_true)
    FP = np.sum(y_pred & ~y_true)
    FN = np.sum(~y_pred & y_true)

    total = TP + TN + FP + FN

    accuracy = (TP + TN) / total
    recall = TP / (TP + FN)  # TPR
    precision = TP / (TP + FP)  # PPV
    f1 = 2 * precision * recall / (precision + recall)
    specificity = TN / (TN + FP)  # TNR
    fpr = FP / (FP + TN)
    fnr = FN / (FN + TP)
    iou = TP / (TP + FP + FN)

    print(f"threshold        : {threshold}")
    print(f"static points    : {TN + FP}")
    print(f"dynamic points   : {TP + FN}")
    print(f"dynamic ratio    : {(TP + FN) / total:.9f}")
    print()

    print(f"TP: {TP}")
    print(f"TN: {TN}")
    print(f"FP: {FP}")
    print(f"FN: {FN}")
    print()

    print(f"Accuracy         : {accuracy:.9f}")
    print(f"Recall / TPR     : {recall:.9f}")
    print(f"Precision        : {precision:.9f}")
    print(f"F1               : {f1:.9f}")
    print(f"Specificity / TNR: {specificity:.9f}")
    print(f"FPR              : {fpr:.9f}")
    print(f"FNR              : {fnr:.9f}")
    print(f"IoU              : {iou:.9f}")
    print()

    print("Conditional probabilities:")
    print(f"P(true static  | marked static)  : {TN / (TN + FN):.9f}")
    print(f"P(true dynamic | marked static)  : {FN / (TN + FN):.9f}")
    print(f"P(true static  | marked dynamic) : {FP / (TP + FP):.9f}")
    print(f"P(true dynamic | marked dynamic) : {TP / (TP + FP):.9f}")
    print(f"P(marked static  | true static)  : {TN / (TN + FP):.9f}")
    print(f"P(marked dynamic | true static)  : {FP / (TN + FP):.9f}")
    print(f"P(marked static  | true dynamic) : {FN / (TP + FN):.9f}")
    print(f"P(marked dynamic | true dynamic) : {TP / (TP + FN):.9f}")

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

dynamic_clouds_files = sorted(Path('dynamic_clouds_folder/').glob('*.pcd'))

def get_merged_cloud(cloud_files):
    points = [pcl.load_XYZI(str(cloud_file)).to_array() for cloud_file in cloud_files]
    merged_points = np.vstack(points)
    merged_cloud = pcl.PointCloud_PointXYZI()
    merged_cloud.from_array(merged_points)
    return merged_cloud

dynamic_merged_cloud_points = get_merged_cloud(dynamic_clouds_files).to_array()

(_, dynamic_to_cloud_idx_map) = get_cloud_idx_mapping(dynamic_merged_cloud_points, gt_cloud_points)
dynamic_mask = np.zeros(gt_cloud_points.shape[0])
dynamic_mask[dynamic_to_cloud_idx_map] = 1

gt_dynamic_mask = gt_cloud_points[:,3]

# and then just call print_stat with any threshold between 0 and 1

print_stats(dynamic_mask, gt_dynamic_mask, threshold=0.5)