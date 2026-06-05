import open3d as o3d
import numpy as np
from src.static_map import dynamic_object_removal
from pathlib import Path
from typing import Iterator, Tuple

def iter_input_dir(input_dir: str) -> Iterator[Tuple[str, np.ndarray]]:
    input_path = Path(input_dir)
    pcd_files = sorted(input_path.glob("*.pcd"))
    for pcd_file in pcd_files:
        stem = pcd_file.stem
        # --- read point cloud ---
        pcd = o3d.io.read_point_cloud(pcd_file)
        points = np.asarray(pcd.points)
        yield stem, points

if __name__ == '__main__':

    parent_dir = "../../../data/00/"
    input_dir = parent_dir + "pcd"
    output_dir = parent_dir + "res"

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dynamic_object_removal.timer.start("Dynamic Object Removal")

    temporal_filter = dynamic_object_removal.TemporalConsistencyFilter()

    mixed_map = o3d.geometry.PointCloud()
    static_map = o3d.geometry.PointCloud()
    dynamic_map = o3d.geometry.PointCloud()

    for idx, (stem, points) in enumerate(iter_input_dir(input_dir)):

        static_filtered, dynamic_filtered = temporal_filter.filter(points)
        if len(static_filtered) == 0:
            continue

        static_points, dynamic_points = dynamic_object_removal.move_dense_queries_to_points(static_filtered, dynamic_filtered)
        # static_points = static_filtered
        # dynamic_points = dynamic_filtered

        mixed_pcd = dynamic_object_removal.np_points_2_point_cloud(points)
        static_pcd = dynamic_object_removal.np_points_2_point_cloud(static_points)
        dynamic_pcd = dynamic_object_removal.np_points_2_point_cloud(dynamic_points)

        filename = output_dir + "/" + stem + ".pcd"
        print("processed = ", filename)

        #o3d.io.write_point_cloud(Path(filename), static_pcd, write_ascii = True)
        o3d.io.write_point_cloud(Path(filename), dynamic_pcd, write_ascii=True)

        mixed_map += mixed_pcd
        static_map += static_pcd
        dynamic_map += dynamic_pcd

    o3d.io.write_point_cloud(Path(parent_dir + "/" + "mixed_map.pcd"), mixed_map, write_ascii=True)
    o3d.io.write_point_cloud(Path(parent_dir + "/" + "static_map.pcd"), static_map, write_ascii=True)
    o3d.io.write_point_cloud(Path(parent_dir + "/" + "dynamic_map.pcd"), dynamic_map, write_ascii=True)

    dynamic_object_removal.timer.stop()
    dynamic_object_removal.timer.print(title="Total", random_colors=True)
