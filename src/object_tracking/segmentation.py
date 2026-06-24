import numpy as np
import open3d as o3d
import argparse
import dztimer

from pathlib import Path
from utils import io_clouds as io
from src.object_tracking.objects import ObjectsAccumulator
from utils.logger_config import setup_logger

logger = setup_logger()

timer = dztimer.Timing()

def iter_input_dir(input_dir):
    pcd_files = sorted(input_dir.glob("*.pcd"))
    for pcd_file in pcd_files:
        stem = pcd_file.stem
        # --- read point cloud ---
        pcd = o3d.io.read_point_cloud(pcd_file)
        yield stem, pcd

def filter_clusters_keep_labels(points, labels, min_points=10, max_points = 150 ):

    # Count points per cluster
    unique_labels, counts = np.unique(labels, return_counts=True)

    # Select labels above threshold
    valid_labels = unique_labels[(counts > min_points) & (counts < max_points)]

    # Optional: remove noise (-1)
    valid_labels = valid_labels[valid_labels != -1]

    # Build mask
    mask = np.isin(labels, valid_labels)

    # Apply filter
    filtered_points = points[mask]
    filtered_labels = labels[mask]

    unique_labels = np.unique(filtered_labels)
    label_map = {old: new for new, old in enumerate(unique_labels)}

    filtered_labels = np.vectorize(label_map.get)(filtered_labels)

    return filtered_points, filtered_labels

def process_frame(pcd, frame_id, eps=0.5, min_points=10):

    timer[1][0].start("DBSCAN - np")
    labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points))
    points = np.asarray(pcd.points)
    timer[1][0].stop()

    timer[1][1].start("Filtered")
    filtered_points, filtered_labels = filter_clusters_keep_labels(points, labels)
    timer[1][1].stop()

    return filtered_points, filtered_labels, int(frame_id)


def process_frames(parent_dir, input_dir, output_dir):

    output_dir.mkdir(parents=True, exist_ok=True)

    accumulator = ObjectsAccumulator()

    timer[0].start("Object detection")

    for stem, pcd in iter_input_dir(input_dir):

        filename = stem + ".pcd"

        timer[1].start("Segmentation")
        points, labels, frame_id = process_frame(pcd, stem)
        timer[1].stop()

        if len(points) == 0:
            continue

        timer[2].start("Accumulator")
        accumulator.add_frame(points, labels, frame_id)
        timer[2].stop()

        timer[3].start("Save")
        out_file = Path(output_dir) / filename
        io.save_pcd(points, labels, out_file)
        timer[3].stop()

        logger.info(f"processed {filename}: {len(points)} points")

    if len(accumulator.points) == 0:
        logger.warning("accumulator.points is empty")
        return

    timer[4].start("Build Connected Components")
    accumulator.build_objects()
    # save_full_state_to_txt(accumulator,"saved_clusters.txt", [22,8,12,23,14,20,17,13,15,11,9,2,7,19,5,3,1,25,41])
    # save_centroids_to_txt(accumulator, "saved_centroids.txt", [22, 8, 12, 23, 14, 20, 17, 13, 15, 11, 9, 2, 7, 19, 5, 3, 1, 25, 41])
    io.save_full_state_to_txt(accumulator)
    io.save_centroids_to_txt(accumulator)
    # save_object_clusters_to_pcd(self,"saved_clusters.pcd", [22,8,12,23,14,20,17,13,15,11,9,2,7,19,5,3,1,25,41])
    timer[4].stop()

    timer[5].start("Build Global Map")
    global_pcd = io.create_colored_point_cloud(accumulator.points, accumulator.object_labels)
    timer[5].stop()

    timer[6].start("Save Global Map")
    global_map = parent_dir / "global_map.pcd"
    o3d.io.write_point_cloud(global_map, global_pcd, write_ascii=True)
    logger.info("global_map.pcd saved")
    timer[6].stop()

    timer[7].start("Save test map")
    io.save_global_map_txt(accumulator, parent_dir)
    logger.info("global_map.txt saved")
    timer[7].stop()

    timer[8].start("Compute velocities")
    accumulator.compute_velocities()
    timer[8].stop()

    timer[9].start("Save motion map")
    global_motion_pcd = io.build_global_cloud_motion(accumulator)
    global_motion = parent_dir / "global_motion.pcd"
    o3d.io.write_point_cloud(global_motion, global_motion_pcd, write_ascii=True)
    logger.info("global_motion.pcd saved")
    timer[9].stop()

    timer[10].start("Save static map")
    global_static_pcd = io.build_global_cloud_static(accumulator)
    global_static = parent_dir / "global_static.pcd"
    o3d.io.write_point_cloud(global_static, global_static_pcd, write_ascii=True)
    logger.info("global_static.pcd saved")
    timer[10].stop()

    timer[0].stop()
    timer.print(title="Total", random_colors=True)

if __name__ == '__main__':
    logger.info("Main started")

    parser = argparse.ArgumentParser(description="Object segmentation and tracking")

    parser.add_argument(
        "--parent-dir",
        type=str,
        default="../../../data/00/",
        help="Base path for dataset directories"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Input PCD directory (overrides --parent-dir)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for processed PCD files"
    )

    args = parser.parse_args()

    parent_dir = Path(args.parent_dir)
    input_dir = Path(args.input_dir) if args.input_dir else parent_dir / "res"
    output_dir = Path(args.output_dir) if args.output_dir else parent_dir / "seg"

    process_frames(parent_dir, input_dir, output_dir)

    logger.info("Main finished")