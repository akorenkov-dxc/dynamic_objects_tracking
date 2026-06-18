import pathlib
import numpy as np
import open3d as o3d
import dztimer

from typing import Iterator, Tuple
from utils import io_clouds as io
from src.object_tracking.objects import ObjectsAccumulator
from utils.logger_config import setup_logger

logger = setup_logger()

timer = dztimer.Timing()

def iter_input_dir(input_dir: str) -> Iterator[Tuple[str, np.ndarray]]:
    input_path = pathlib.Path(input_dir)
    pcd_files = sorted(input_path.glob("*.pcd"))
    for pcd_file in pcd_files:
        stem = pcd_file.stem
        # --- read point cloud ---
        pcd = o3d.io.read_point_cloud(pcd_file)
        points = np.asarray(pcd.points)
        yield stem, points


def filter_clusters_keep_labels(points, labels, min_points=30):

    # Count points per cluster
    unique_labels, counts = np.unique(labels, return_counts=True)

    # Select labels above threshold
    valid_labels = unique_labels[counts < min_points]

    # Optional: remove noise (-1)
    valid_labels = valid_labels[valid_labels != -1]

    # Build mask
    mask = np.isin(labels, valid_labels)

    # Apply filter
    filtered_points = points[mask]
    filtered_labels = labels[mask]

    unique_labels = np.unique(filtered_labels)
    label_map = {old: new for new, old in enumerate(unique_labels)}

    filtered_labels = np.array([label_map[l] for l in filtered_labels])

    return filtered_points, filtered_labels


def process_frame(point_cloud, frame_id):

    timer[2][0].start("To np array")
    points = np.asarray(point_cloud.points)
    timer[2][0].stop()

    timer[2][1].start("DBSCAN - np")
    labels = np.array(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).cluster_dbscan(eps=1.5, min_points=10))
    timer[2][1].stop()

    timer[2][2].start("Filtered")
    filtered_points, filtered_labels = filter_clusters_keep_labels(points, labels, min_points=150)
    timer[2][2].stop()

    frame_ids = [frame_id] * len(filtered_labels)

    return filtered_points, filtered_labels, frame_ids

def process_frames(parent_dir: str = "", input_dir: str = "", output_dir: str = ""):

    output_path = pathlib.Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    accumulator = ObjectsAccumulator()

    timer[0].start("Object detection")

    for idx, (stem, points) in enumerate(iter_input_dir(input_dir)):

        filename = stem + ".pcd"
        logger.info("processed " + filename)

        timer[1].start("Reading")
        input_path = pathlib.Path(input_dir + filename)
        input_pcd = o3d.io.read_point_cloud(input_path)
        timer[1].stop()

        timer[2].start("Segmentation")
        points, labels, frame_id = process_frame(input_pcd, str(stem))
        timer[2].stop()

        timer[3].start("Accumulator")
        accumulator.add_frame(points, frame_id)
        timer[3].stop()

        timer[5].start("Save")
        output_path = pathlib.Path(output_dir + filename)
        io.save_pcd(points, labels, output_path)
        timer[5].stop()

    timer[4].start("Build Connected Components")
    accumulator.build_objects()
    timer[4].stop()

    timer[6].start("Build Global Map")
    global_pcd = io.create_colored_point_cloud(accumulator.points, accumulator.labels)
    timer[6].stop()

    timer[7].start("Save Global Map")
    o3d.io.write_point_cloud(parent_dir + "global_map.pcd", global_pcd, write_ascii=True)
    logger.info("global_map.pcd saved")
    timer[7].stop()

    timer[8].start("Save test map")
    io.save_global_map_txt(accumulator, parent_dir)
    logger.info("global_map.txt saved")
    timer[8].stop()

    timer[9].start("Compute velocities")
    accumulator.compute_velocities()
    timer[9].stop()

    timer[10].start("Save motion map")
    global_motion_pcd = io.build_global_cloud_motion(accumulator)
    o3d.io.write_point_cloud(parent_dir + "global_motion.pcd", global_motion_pcd, write_ascii=True)
    logger.info("global_motion.pcd saved")
    timer[10].stop()

    timer[11].start("Save static map")
    global_motion_pcd = io.build_global_cloud_static(accumulator)
    o3d.io.write_point_cloud(parent_dir + "global_static_map.pcd", global_motion_pcd, write_ascii=True)
    logger.info("global_motion.pcd saved")
    timer[11].stop()

    timer[0].stop()
    timer.print(title="Total", random_colors=True)

if __name__ == '__main__':
    logger.info("Main started")

    parent_dir = "../../../data/00/"
    input_dir = parent_dir + "res/"
    output_dir = parent_dir + "seg/"

    process_frames(parent_dir, input_dir, output_dir)
    logger.info("Main finished")