# {
#   "position": { "x": 1.2, "y": -0.5, "z": 0.1 },
#   "orientation": { "qx": 0.0, "qy": 0.0, "qz": 0.3826834, "qw": 0.9238795 }
# }

import open3d as o3d
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from typing import Iterator, Tuple, Dict

def iter_clouds_with_metadata(input_dir: str,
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

    pcd_files = sorted(input_dir.glob("*.pcd"))

    if not pcd_files:
        raise RuntimeError(f"No .pcd files found in {input_dir}")

    for pcd_path in pcd_files:

        stem = pcd_path.stem
        json_path = input_dir / f"{stem}.json"

        if not json_path.exists():
            raise FileNotFoundError(f"Missing metadata for {pcd_path.name}")
            #break

        # --- read point cloud ---
        pcd = o3d.io.read_point_cloud(pcd_path)

        points = np.asarray(pcd.points)
        # --- read metadata ---
        with open(json_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        yield stem, points, metadata


def pose_to_t_and_q(T):
    # Extract translation
    t = T[:3, 3]

    # Extract rotation matrix
    R_mat = T[:3, :3]

    # Convert to quaternion (x, y, z, w)
    quat = Rotation.from_matrix(R_mat).as_quat()

    return t, quat

def pose_to_T(meta):
    """JSON metadata → 4×4 transformation matrix"""
    t = meta["position"]
    q = meta["orientation"]

    # Create rotation object
    rotation = Rotation.from_quat([q["qx"], q["qy"], q["qz"], q["qw"]])

    # Convert to rotation matrix
    rot_matrix = rotation.as_matrix()

    T = np.eye(4)
    T[:3, :3] = rot_matrix
    T[:3, 3] = [t["x"], t["y"], t["z"]]

    return T

# =========================
# Save pcd with intensity
# =========================

def encode_rgb(r, g, b):
    rgb_int = (r << 16) | (g << 8) | b
    rgb_float = np.frombuffer(np.uint32(rgb_int).tobytes(), dtype=np.float32)[0]
    return rgb_float

def save_pcd_with_rgb(filename, pcd, view_port):

    name_no_ext = int(Path(filename).stem)

    if int(name_no_ext) == 0:
        rgb_float = encode_rgb(1, 0, 0)
    else:
        rgb_float = encode_rgb(0, 1, 0)

    points = np.asarray(pcd.points)

    n = points.shape[0]

    x = view_port[0]
    y = view_port[1]
    z = view_port[2]
    qw = view_port[6]
    qx = view_port[3]
    qy = view_port[4]
    qz = view_port[5]

    with open(filename, "w") as f:
        f.write("# .PCD v0.7 - Point Cloud Data file format\n")
        f.write("VERSION .7\n")
        f.write("FIELDS x y z rgb\n")
        f.write("SIZE 4 4 4 4\n")
        f.write("TYPE F F F F\n")
        f.write("COUNT 1 1 1 1\n")
        f.write(f"WIDTH {n}\n")
        f.write("HEIGHT 1\n")
        f.write(f"VIEWPOINT {x} {y} {z} {qw} {qx} {qy} {qz}\n")
        f.write(f"POINTS {n}\n")
        f.write("DATA ascii\n")

        for i in range(n):
            f.write(f"{points[i,0]} {points[i,1]} {points[i,2]} {rgb_float}\n")

        print(f"Saved {filename}")
#================================================================================
#================================================================================
#================================================================================

input_dir = Path("./input")
output_dir = Path("./output_pcd")

aligned_clouds = []
aligned_clouds_0 = []
view_points = [pose_to_t_and_q(np.eye(4))]

T0_inv = None  # инверсия позы первого кадра

for idx, (stem, points, meta) in enumerate(iter_clouds_with_metadata(input_dir)):

    print(" file " + str(idx))

    # --- создать Open3D cloud ---
    xyz = points[:, :3]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd_0 = o3d.geometry.PointCloud()
    pcd_0.points = o3d.utility.Vector3dVector(xyz)

    # --- получить глобальную позу ---
    Ti = pose_to_T(meta)

    if idx == 0:
        # первый кадр — он и есть начало координат
        T0_inv = np.linalg.inv(Ti)
        pcd.paint_uniform_color([1, 0, 0])  # красный
    else:
        # привести в систему координат первого кадра
        Ti_to_T0 = T0_inv @ Ti
        pcd.transform(Ti_to_T0)
        pcd.paint_uniform_color([0, 1, 0])  # зелёный
        view_points.append(pose_to_t_and_q(Ti_to_T0))

    aligned_clouds.append(pcd)
    aligned_clouds_0.append(pcd_0)

output_dir.mkdir(parents=True, exist_ok=True)

for idx, pcd in enumerate(aligned_clouds):

    translation = view_points[idx][0]
    quaternion = view_points[idx][1]
    #view_port = translation[0], translation[1], translation[2], quaternion[0], quaternion[1], quaternion[2], quaternion[3]
    view_port = 0, 0, 0, 0, 0, 0, 1

    filename = output_dir / f"{idx:06d}.pcd"
    save_pcd_with_rgb(filename, pcd, view_port)

g_map = o3d.geometry.PointCloud()
for idx, pcd in enumerate(aligned_clouds):
    g_map += pcd

o3d.io.write_point_cloud(
    "gt_cloud.pcd",
    g_map,
    write_ascii=True    # True = ASCII, False = binary
)
