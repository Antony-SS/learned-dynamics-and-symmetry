from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

DEFAULT_ROOT = Path(__file__).resolve().parent / "forzaeth-sysid-benchmark"


@dataclass
class PreparedDrive:
    name: str
    position: np.ndarray       # (N, 2) -> x, y (world frame)
    rotation: np.ndarray       # (N, 2, 2) -> SO(2)
    velocity_body: np.ndarray  # (N, 2) -> vx, vy (rotated into body frame)
    omega_z: np.ndarray        # (N,) -> yaw rate
    controls: np.ndarray       # (N-1, 2) -> [servo_pos, motor_speed]
    dt: np.ndarray             # (N-1,)


def _quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _yaw_to_matrix(yaw: np.ndarray) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    mat = np.empty((len(yaw), 2, 2), dtype=np.float32)
    mat[:, 0, 0] = c
    mat[:, 0, 1] = -s
    mat[:, 1, 0] = s
    mat[:, 1, 1] = c
    return mat


def load_forzaeth_drive(
    bag_path: str | Path,
    pose_topic: str = "/vrpn_client_node/Car_2_Tracking/pose",
    twist_topic: str = "/vrpn_client_node/Car_2_Tracking/twist",
    steer_topic: str = "/commands/servo/position",
    motor_topic: str = "/commands/motor/speed",
) -> PreparedDrive:
    bag_path = Path(bag_path)
    typestore = get_typestore(Stores.ROS1_NOETIC)
    wanted = {pose_topic, twist_topic, steer_topic, motor_topic}

    pose_t, pose_data = [], []
    twist_t, twist_data = [], []
    steer_t, steer_data = [], []
    motor_t, motor_data = [], []

    with Reader(bag_path) as reader:
        connections = [c for c in reader.connections if c.topic in wanted]
        found = {c.topic for c in connections}
        if found != wanted:
            raise ValueError(f"Missing topics: {wanted - found}")

        for conn, timestamp, rawdata in reader.messages(connections=connections):
            msg = typestore.deserialize_ros1(rawdata, conn.msgtype)
            t_sec = timestamp * 1e-9

            if conn.topic == pose_topic:
                p = msg.pose.position
                q = msg.pose.orientation
                pose_t.append(t_sec)
                pose_data.append([p.x, p.y, _quat_to_yaw(q.x, q.y, q.z, q.w)])
            elif conn.topic == twist_topic:
                v = msg.twist.linear
                w = msg.twist.angular
                twist_t.append(t_sec)
                twist_data.append([v.x, v.y, w.z])
            elif conn.topic == steer_topic:
                steer_t.append(t_sec)
                steer_data.append(float(msg.data))
            elif conn.topic == motor_topic:
                motor_t.append(t_sec)
                motor_data.append(float(msg.data))

    pose_t = np.asarray(pose_t, dtype=np.float64)
    pose_data = np.asarray(pose_data, dtype=np.float32)
    twist_t = np.asarray(twist_t, dtype=np.float64)
    twist_data = np.asarray(twist_data, dtype=np.float32)
    steer_t = np.asarray(steer_t, dtype=np.float64)
    steer_data = np.asarray(steer_data, dtype=np.float32)
    motor_t = np.asarray(motor_t, dtype=np.float64)
    motor_data = np.asarray(motor_data, dtype=np.float32)

    # Restrict to the overlapping time window across all 4 streams
    t_start = max(pose_t[0], twist_t[0], steer_t[0], motor_t[0])
    t_end = min(pose_t[-1], twist_t[-1], steer_t[-1], motor_t[-1])
    mask = (pose_t >= t_start) & (pose_t <= t_end)
    pose_t = pose_t[mask]
    pose_data = pose_data[mask]

    # Zero-Order Hold alignment to the mocap pose timestamps
    twist_idx = np.searchsorted(twist_t, pose_t, side="right") - 1
    steer_idx = np.searchsorted(steer_t, pose_t[:-1], side="right") - 1
    motor_idx = np.searchsorted(motor_t, pose_t[:-1], side="right") - 1

    aligned_twist = twist_data[twist_idx]
    aligned_controls = np.column_stack([steer_data[steer_idx], motor_data[motor_idx]])

    rotation = _yaw_to_matrix(pose_data[:, 2])

    # VRPN twist is in world frame; rotate into body frame (R^T @ v_world)
    vel_world = aligned_twist[:, 0:2]
    vel_body = np.einsum("nji,nj->ni", rotation, vel_world)

    return PreparedDrive(
        name=bag_path.stem,
        position=pose_data[:, 0:2],
        rotation=rotation,
        velocity_body=vel_body,
        omega_z=aligned_twist[:, 2],
        controls=aligned_controls,
        dt=np.diff(pose_t).astype(np.float32),
    )


def make_horizon_windows(drive: PreparedDrive, horizon: int = 20):
    n_steps = len(drive.dt)
    num_windows = n_steps - horizon + 1

    vel_full = np.column_stack([drive.velocity_body, drive.omega_z])

    init_pos = drive.position[:num_windows]
    init_rot = drive.rotation[:num_windows]
    init_vel = vel_full[:num_windows]

    ctrl_seq = np.stack([drive.controls[i : i + horizon] for i in range(num_windows)])
    dt_seq = np.stack([drive.dt[i : i + horizon] for i in range(num_windows)])
    target_pos = np.stack([drive.position[i + 1 : i + 1 + horizon] for i in range(num_windows)])

    return init_pos, init_rot, init_vel, ctrl_seq, dt_seq, target_pos

def load_forzaeth_prepared(
    root: str | Path | None = None,
) -> tuple[list[PreparedDrive], list[PreparedDrive], list[PreparedDrive]]:
    """Loads all .bag files from data/ and splits into train (easy), val (medium), test (hard)."""
    root = DEFAULT_ROOT if root is None else Path(root)
    data_dir = root / "data"
    bags = sorted(data_dir.glob("*.bag"))
    if not bags:
        raise FileNotFoundError(f"No .bag files found under {data_dir}. Run fetch.py first.")

    train, val, test = [], [], []
    for bag in bags:
        drive = load_forzaeth_drive(bag)
        if "easy" in bag.name:
            train.append(drive)
        elif "medium" in bag.name:
            val.append(drive)
        else:
            test.append(drive)

    return train, val, test