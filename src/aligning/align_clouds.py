# {
#   "position": { "x": 1.2, "y": -0.5, "z": 0.1 },
#   "orientation": { "qx": 0.0, "qy": 0.0, "qz": 0.3826834, "qw": 0.9238795 }
# }

from pathlib import Path
import open3d as o3d
from pathlib import Path
import json
import numpy as np
from typing import Iterator, Tuple, Dict

##
## ДЛЯ набора данных LOXO
##

def iter_clouds_with_metadata(
    input_dir: str,
    fields_per_point: int = 4
) -> Iterator[Tuple[str, np.ndarray, Dict]]:
    """
    Iterate over point clouds (*.bin) and matching metadata (*.json).

    Yields:
        (stem, points[N, fields], metadata_dict)

    Raises:
        FileNotFoundError if matching JSON is missing
    """
    input_dir = Path(input_dir)

    bin_files = sorted(input_dir.glob("*.bin"))

    if not bin_files:
        raise RuntimeError(f"No .bin files found in {input_dir}")

    for bin_path in bin_files:
        stem = bin_path.stem
        json_path = input_dir / f"{stem}.json"

        if not json_path.exists():
            raise FileNotFoundError(f"Missing metadata for {bin_path.name}")

        # --- read point cloud ---
        points = np.fromfile(bin_path, dtype=np.float32)

        if points.size % fields_per_point != 0:
            raise ValueError(
                f"{bin_path.name}: incompatible size "
                f"({points.size} not divisible by {fields_per_point})"
            )

        points = points.reshape(-1, fields_per_point)

        # --- read metadata ---
        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        yield stem, points, metadata

def quat_to_R(qw, qx, qy, qz):
    """Quaternion (w,x,y,z) → rotation matrix"""
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ])


def pose_to_T(meta):
    """JSON metadata → 4×4 transformation matrix"""
    t = meta["position"]
    q = meta["orientation"]

    R = quat_to_R(q["qw"], q["qx"], q["qy"], q["qz"])

    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [t["x"], t["y"], t["z"]]
    return T

def write_to_bin(points: np.ndarray, filename: Path):
    # Convert to NumPy (XYZ)
    points = np.asarray(pcd.points, dtype=np.float32)

    # Add intensity = 0.0
    intensity = np.zeros((points.shape[0], 1), dtype=np.float32)

    # KITTI format: x y z intensity
    kitti_points = np.hstack((points, intensity))

    # Save to .bin

    kitti_points.tofile(str(filename))


#================================================================================
#================================================================================
#================================================================================

input_dir = Path("./input")
output_dir = Path("./output")

aligned_clouds = []

T0_inv = None  # инверсия позы первого кадра

for idx, (stem, points, meta) in enumerate(iter_clouds_with_metadata(input_dir)):

    print(" file " + str(idx))

    pcd = o3d.geometry.PointCloud()

    xyz = points[:, :3]

    # --- создать Open3D cloud ---
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)

    # --- получить глобальную позу ---
    Ti = pose_to_T(meta)

    if idx == 0:
        # первый кадр — он и есть начало координат
        T0_inv = np.linalg.inv(Ti)
        pcd.paint_uniform_color([1, 0, 0])  # красный
    else:
        # привести в систему координат первого кадра
        Ti_to_0 = T0_inv @ Ti
        pcd.transform(Ti_to_0)
        pcd.paint_uniform_color([0, 1, 0])  # зелёный

    aligned_clouds.append(pcd)


output_dir = Path("output_pcd")
output_dir.mkdir(parents=True, exist_ok=True)

for idx, pcd in enumerate(aligned_clouds):
    filename = output_dir / f"{idx:06d}.pcd"

    o3d.io.write_point_cloud(
        str(filename),
        pcd,
        write_ascii=True    # True = ASCII, False = binary
    )

    filename_bin = output_dir / f"{idx:06d}.bin"
    write_to_bin(pcd.points, filename_bin)

g_map = o3d.geometry.PointCloud()
for idx, pcd in enumerate(aligned_clouds):
    g_map += pcd

o3d.io.write_point_cloud(
    "g_map.pcd",
    g_map,
    write_ascii=True    # True = ASCII, False = binary
)

