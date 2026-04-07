#!/usr/bin/env python3
import argparse
import math
import os
import time

import numpy as np
import rospy
from std_msgs.msg import Float64MultiArray


EE_TOPIC = "/gen3_2f/robot_ee_pose"
TARGET_TOPIC = "/gen3_2f/robot_target"
OBSTACLE_TOPIC = "/gen3_2f/human_state"

ee_msg = None


class LiveXYPlot:
    def __init__(self, trail_len=300, xlim=(0.15, 0.75), ylim=(-0.5, 0.5)):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        self.plt = plt
        self.Circle = Circle
        self.trail_len = int(trail_len)
        self.trail_x, self.trail_y = [], []

        self.plt.ion()
        self.fig, self.ax = self.plt.subplots(figsize=(6, 6))
        self.ax.set_title("Gen3 EE / Obstacle in XY Plane")
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(*ylim)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.grid(True, alpha=0.3)

        (self.ee_point,) = self.ax.plot([], [], "bo", ms=6, label="EE")
        (self.ee_trail,) = self.ax.plot([], [], "b-", lw=1.0, alpha=0.5, label="EE trail")
        (self.target_point,) = self.ax.plot([], [], "go", ms=5, alpha=0.8, label="Target")
        (self.nominal_traj,) = self.ax.plot([], [], "k--", lw=1.2, alpha=0.8, label="Nominal traj")
        (self.planned_traj,) = self.ax.plot([], [], "m-", lw=1.5, alpha=0.8, label="Planned traj")

        self.obstacle_circle = Circle((0.0, 0.0), 0.03, fill=False, color="r", lw=2.0, label="Obstacle")
        self.ax.add_patch(self.obstacle_circle)
        self.ax.legend(loc="upper right")

        self.fig.tight_layout()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def set_paths(self, nominal_xyz, planned_xyz):
        self.nominal_traj.set_data(nominal_xyz[:, 0], nominal_xyz[:, 1])
        self.planned_traj.set_data(planned_xyz[:, 0], planned_xyz[:, 1])
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def update(self, ee_xyz, obstacle_xyz, obstacle_radius, target_xyz=None):
        x, y = float(ee_xyz[0]), float(ee_xyz[1])
        self.trail_x.append(x)
        self.trail_y.append(y)
        if len(self.trail_x) > self.trail_len:
            self.trail_x = self.trail_x[-self.trail_len:]
            self.trail_y = self.trail_y[-self.trail_len:]

        self.ee_point.set_data([x], [y])
        self.ee_trail.set_data(self.trail_x, self.trail_y)

        ox, oy = float(obstacle_xyz[0]), float(obstacle_xyz[1])
        self.obstacle_circle.center = (ox, oy)
        self.obstacle_circle.radius = float(obstacle_radius)

        if target_xyz is not None:
            self.target_point.set_data([float(target_xyz[0])], [float(target_xyz[1])])

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def reset_episode(self):
        self.trail_x, self.trail_y = [], []
        self.ee_point.set_data([], [])
        self.ee_trail.set_data([], [])
        self.target_point.set_data([], [])
        self.nominal_traj.set_data([], [])
        self.planned_traj.set_data([], [])
        self.obstacle_circle.radius = 0.0
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def close(self):
        self.plt.ioff()
        self.plt.close(self.fig)


def ee_cb(msg):
    global ee_msg
    ee_msg = msg


def parse_ee_position(msg):
    arr = np.asarray(msg.data, dtype=np.float32)
    if arr.shape[0] < 3:
        raise ValueError(f"robot_ee_pose has {arr.shape[0]} values, expected at least 3")
    return arr[:3].copy()


def make_transform(x, y, z):
    T = np.eye(4, dtype=np.float32)
    T[0, 3] = x
    T[1, 3] = y
    T[2, 3] = z
    return T


def publish_target(pub, T_target):
    msg = Float64MultiArray()
    msg.data = T_target.reshape(-1).astype(np.float32).tolist()
    pub.publish(msg)


def publish_obstacle(pub, obstacle_xyz, obstacle_radius):
    msg = Float64MultiArray()
    msg.data = [
        float(obstacle_radius),
        float(obstacle_xyz[0]),
        float(obstacle_xyz[1]),
        float(obstacle_xyz[2]),
        0.0, 0.0, 0.0,
    ]
    pub.publish(msg)


def wait_for_settle(pub, rate, target_T, args):
    global ee_msg
    target_pos = target_T[:3, 3].copy()
    stable_count = 0
    start_time = rospy.Time.now().to_sec()
    prev_pos, prev_time = None, None

    while not rospy.is_shutdown():
        now = rospy.Time.now().to_sec()
        publish_target(pub, target_T)

        if ee_msg is None:
            rate.sleep()
            continue

        curr_pos = parse_ee_position(ee_msg)
        pos_err = np.linalg.norm(curr_pos - target_pos)

        if prev_pos is None:
            lin_speed = np.inf
        else:
            dt = max(now - prev_time, 1e-6)
            lin_speed = np.linalg.norm((curr_pos - prev_pos) / dt)

        settled = (pos_err < args.settle_pos_tol) and (lin_speed < args.settle_lin_vel_tol)
        stable_count = stable_count + 1 if settled else 0

        if stable_count >= args.settle_stable_steps:
            return True
        if now - start_time > args.settle_timeout:
            rospy.logwarn(f"Settle timeout: pos_err={pos_err:.4f}, lin_speed={lin_speed:.4f}")
            return False

        prev_pos = curr_pos.copy()
        prev_time = now
        rate.sleep()

    return False


def figure8_xyz(t, center, rx, ry, signed_speed, phase=0.0):
    cx, cy, cz = center
    s = signed_speed * t + phase
    x = cx + 2.0 * rx * np.sin(s) * np.cos(s) / (1.0 + np.sin(s) ** 2)
    y = cy + ry * np.cos(s) / (1.0 + np.sin(s) ** 2)
    return np.array([x, y, cz], dtype=np.float32)


def period_from_speed(signed_speed):
    speed = abs(float(signed_speed))
    return np.inf if speed < 1e-8 else 2.0 * np.pi / speed


def build_nominal_traj(p, args, horizon_steps, dt):
    traj = np.zeros((horizon_steps, 3), dtype=np.float32)
    for k in range(horizon_steps):
        traj[k] = figure8_xyz(
            t=k * dt,
            center=(p["cx"], p["cy"], p["cz"]),
            rx=p["rx"],
            ry=p["ry"],
            signed_speed=p["signed_speed"],
            phase=args.phase,
        )
    return traj


def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-8:
        return np.zeros_like(v)
    return v / n


def tangent_at(path_xyz, k):
    k0 = max(0, k - 1)
    k1 = min(len(path_xyz) - 1, k + 1)
    return unit(path_xyz[k1, :2] - path_xyz[k0, :2])


def bezier_cubic(P0, P1, P2, P3, n):
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    omt = 1.0 - t
    return (
        (omt ** 3) * P0[None, :]
        + 3.0 * (omt ** 2) * t * P1[None, :]
        + 3.0 * omt * (t ** 2) * P2[None, :]
        + (t ** 3) * P3[None, :]
    )


def variant_side_profile(variant_idx, variants_per_collection):
    half = max(1, int(variants_per_collection) // 2)
    side = -1.0 if variant_idx < half else 1.0
    local_idx = variant_idx % half
    alpha = 0.0 if half == 1 else local_idx / float(half - 1)
    side_name = "left" if side < 0 else "right"
    return side, side_name, local_idx, alpha, half


def local_bypass_segment(nominal_xyz, obstacle_xyz, obstacle_radius, variant_idx, args, rng):
    """
    Build one local bypass patch around the obstacle.

    Diversity behavior:
    - side is balanced by variant_idx: first half one side, second half the other
    - all other shape parameters are sampled randomly within user-provided ranges
    - outside the local patch, the trajectory stays exactly nominal
    """
    obs_xy = obstacle_xyz[:2]
    dists = np.linalg.norm(nominal_xyz[:, :2] - obs_xy[None, :], axis=1)
    kc = int(np.argmin(dists))

    # Keep side balanced within each collection group.
    half = max(1, args.variants_per_collection // 2)
    side = -1.0 if variant_idx < half else 1.0  # -1: right, +1: left

    # Randomize shape parameters within ranges.
    half_w = int(rng.integers(
        int(args.bypass_half_width_min),
        int(args.bypass_half_width_max) + 1,
    ))
    clearance = obstacle_radius + rng.uniform(
        args.bypass_clearance_min,
        args.bypass_clearance_max,
    )
    long_shift = rng.uniform(
        -args.bypass_longitudinal_shift,
        args.bypass_longitudinal_shift,
    )
    bulge = rng.uniform(
        args.bypass_bulge_min,
        args.bypass_bulge_max,
    )
    pull = rng.uniform(
        args.bypass_pocket_pull_min,
        args.bypass_pocket_pull_max,
    )
    lateral = rng.uniform(args.bypass_lateral_min, args.bypass_lateral_max)
    entry_lat = lateral
    exit_lat = lateral

    i0 = max(0, kc - half_w)
    i1 = min(len(nominal_xyz) - 1, kc + half_w)

    P0 = nominal_xyz[i0].copy()
    Pc = nominal_xyz[kc].copy()
    P3 = nominal_xyz[i1].copy()

    t0 = tangent_at(nominal_xyz, i0)
    tc = tangent_at(nominal_xyz, kc)
    t3 = tangent_at(nominal_xyz, i1)

    n0 = np.array([-t0[1], t0[0]], dtype=np.float32)
    nc = np.array([-tc[1], tc[0]], dtype=np.float32)
    n3 = np.array([-t3[1], t3[0]], dtype=np.float32)

    # Pocket point: offset from obstacle along local normal, plus a small
    # shift along the local tangent to make shapes less repetitive.
    pocket_xy = obs_xy + side * clearance * nc + long_shift * tc
    pocket = np.array([pocket_xy[0], pocket_xy[1], Pc[2]], dtype=np.float32)

    chord = np.linalg.norm(P3[:2] - P0[:2])
    handle_len = max(args.bypass_handle_min, bulge * chord)

    # Entry/exit handles.
    P1 = np.array([
        P0[0] + handle_len * t0[0] + side * entry_lat * n0[0],
        P0[1] + handle_len * t0[1] + side * entry_lat * n0[1],
        P0[2],
    ], dtype=np.float32)

    P2 = np.array([
        P3[0] - handle_len * t3[0] + side * exit_lat * n3[0],
        P3[1] - handle_len * t3[1] + side * exit_lat * n3[1],
        P3[2],
    ], dtype=np.float32)

    # Pull handles toward the pocket to create the rounded local detour.
    P1[:2] = (1.0 - pull) * P1[:2] + pull * pocket[:2]
    P2[:2] = (1.0 - pull) * P2[:2] + pull * pocket[:2]

    local_n = i1 - i0 + 1
    curve = bezier_cubic(P0, P1, P2, P3, local_n)

    # Hard clearance projection around the obstacle.
    min_allowed = obstacle_radius + args.bypass_hard_margin
    for k in range(local_n):
        delta = curve[k, :2] - obs_xy
        dist = np.linalg.norm(delta)
        if dist < min_allowed:
            direction = np.array([1.0, 0.0], dtype=np.float32) if dist < 1e-8 else delta / dist
            curve[k, :2] = obs_xy + direction * min_allowed

    planned = nominal_xyz.copy()
    planned[i0:i1 + 1] = curve

    info = {
        "side": "left" if side > 0 else "right",
        "clearance": clearance,
        "long_shift": long_shift,
        "bulge": bulge,
        "pull": pull,
        "half_w": half_w,
    }
    return planned, info

def smooth_local_patch(planned_xyz, nominal_xyz, obstacle_xyz, args):
    obs_xy = obstacle_xyz[:2]
    dists = np.linalg.norm(nominal_xyz[:, :2] - obs_xy[None, :], axis=1)
    kc = int(np.argmin(dists))

    # use the maximum local patch width for smoothing support
    half_w = int(args.bypass_half_width_max)
    i0 = max(0, kc - half_w)
    i1 = min(len(nominal_xyz) - 1, kc + half_w)

    out = planned_xyz.copy()
    for _ in range(args.bypass_smooth_passes):
        new_xy = out[:, :2].copy()
        for k in range(max(1, i0), min(len(out) - 1, i1 + 1)):
            lap = out[k - 1, :2] - 2.0 * out[k, :2] + out[k + 1, :2]
            new_xy[k] = out[k, :2] + args.bypass_smooth_alpha * lap
        out[:, :2] = new_xy
        out[:i0] = nominal_xyz[:i0]
        out[i1 + 1:] = nominal_xyz[i1 + 1:]
    return out

def build_episode_plan(p, args, dt, variant_idx, rng):
    period = period_from_speed(p["signed_speed"])
    steps = min(int(math.ceil(period * args.hz)) + 1, args.max_plan_steps)

    nominal_xyz = build_nominal_traj(p, args, steps, dt)
    obstacle_xyz = np.array([p["obstacle_x"], p["obstacle_y"], p["obstacle_z"]], dtype=np.float32)

    planned_xyz, info = local_bypass_segment(
        nominal_xyz=nominal_xyz,
        obstacle_xyz=obstacle_xyz,
        obstacle_radius=p["obstacle_radius"],
        variant_idx=variant_idx,
        args=args,
        rng=rng,
    )
    planned_xyz = smooth_local_patch(
        planned_xyz=planned_xyz,
        nominal_xyz=nominal_xyz,
        obstacle_xyz=obstacle_xyz,
        args=args,
    )
    return nominal_xyz, planned_xyz, info

def limit_position_step(prev_xyz_cmd, target_xyz, max_step):
    delta = target_xyz - prev_xyz_cmd
    dist = np.linalg.norm(delta)
    if dist > max_step and dist > 1e-12:
        delta = delta / dist * max_step
    return prev_xyz_cmd + delta


def save_dataset(save_path, observations, actions, next_observations, terminals, timeouts,
                 episode_ends, timestamps, episode_ids, episode_steps, figure8_params, obstacle_params):
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    np.savez_compressed(
        save_path,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        next_observations=np.asarray(next_observations, dtype=np.float32),
        terminals=np.asarray(terminals, dtype=bool),
        timeouts=np.asarray(timeouts, dtype=bool),
        episode_ends=np.asarray(episode_ends, dtype=np.int64),
        timestamps=np.asarray(timestamps, dtype=np.float64),
        episode_ids=np.asarray(episode_ids, dtype=np.int64),
        episode_steps=np.asarray(episode_steps, dtype=np.int64),
        figure8_params=np.asarray(figure8_params, dtype=np.float32),
        obstacle_params=np.asarray(obstacle_params, dtype=np.float32),
    )

    print(f"\nSaved dataset to: {save_path}")
    print(f"observations: {np.asarray(observations).shape}")
    print(f"actions: {np.asarray(actions).shape}")
    print(f"next_observations: {np.asarray(next_observations).shape}")
    print(f"episode_ends: {np.asarray(episode_ends).shape}")


def sample_obstacle_params(args, rng, traj_params):
    radius = rng.uniform(args.obstacle_radius_min, args.obstacle_radius_max)

    if args.fixed_obstacle:
        return {
            "obstacle_x": args.obstacle_x,
            "obstacle_y": args.obstacle_y,
            "obstacle_z": args.obstacle_z,
            "obstacle_radius": radius,
        }

    cx, cy, cz = traj_params["cx"], traj_params["cy"], traj_params["cz"]
    rx, ry = traj_params["rx"], traj_params["ry"]
    x_min, x_max = cx - rx - args.obstacle_x_margin, cx + rx + args.obstacle_x_margin
    y_min, y_max = cy - ry - args.obstacle_y_margin, cy + ry - args.obstacle_y_clearance
    obstacle_z = cz + args.obstacle_z_offset

    for _ in range(256):
        if rng.uniform() < args.obstacle_near_traj_prob:
            s = rng.uniform(0.0, 2.0 * np.pi)
            x_nom = cx + 2.0 * rx * np.sin(s) * np.cos(s) / (1.0 + np.sin(s) ** 2)
            y_nom = cy + ry * np.cos(s) / (1.0 + np.sin(s) ** 2)
            obstacle_x = float(np.clip(x_nom + rng.normal(0.0, args.obstacle_near_traj_x_std), x_min, x_max))
            obstacle_y = float(np.clip(y_nom + rng.normal(0.0, args.obstacle_near_traj_y_std), y_min, y_max))
        else:
            obstacle_x = rng.uniform(x_min, x_max)
            obstacle_y = rng.uniform(y_min, y_max)

        start_xyz = np.array([args.start_x, args.start_y, args.start_z], dtype=np.float32)
        obstacle_xyz = np.array([obstacle_x, obstacle_y, obstacle_z], dtype=np.float32)
        if np.linalg.norm(start_xyz - obstacle_xyz) >= args.obstacle_start_clearance:
            return {
                "obstacle_x": obstacle_x,
                "obstacle_y": obstacle_y,
                "obstacle_z": obstacle_z,
                "obstacle_radius": radius,
            }

    raise RuntimeError("Failed to sample a valid obstacle.")


def sample_base_collection(args, rng):
    direction = rng.choice([-1.0, 1.0]) if args.randomize_direction else (-1.0 if args.signed_speed < 0 else 1.0)

    if args.randomize:
        speed_mag = rng.uniform(args.speed_min, args.speed_max)
        rx = rng.uniform(args.rx_min, args.rx_max)
        ry = rng.uniform(args.ry_min, args.ry_max)
        cx, cy, cz = args.start_x, args.start_y - ry, args.start_z
    else:
        speed_mag = abs(args.signed_speed)
        cx, cy, cz = args.cx, args.cy, args.cz
        rx, ry = args.rx, args.ry

    p = {
        "cx": cx,
        "cy": cy,
        "cz": cz,
        "rx": rx,
        "ry": ry,
        "signed_speed": direction * speed_mag,
    }
    p.update(sample_obstacle_params(args, rng, p))
    return p


def should_end_episode(step, next_pos, end_target_xyz, min_return_step, return_tolerance):
    return step >= min_return_step and np.linalg.norm(next_pos - end_target_xyz) <= return_tolerance


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--save_path", type=str, default="/home/patricia/Desktop/Learn/projects/diffusion-koopman/CleanDiffuser/spark/data/figure8_obstacle/kinova_gen3_figure8_obstacle_avoid_pos_delta.npz")
    parser.add_argument("--hz", type=float, default=50.0)
    parser.add_argument("--num_episodes", type=int, default=3200)
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--save_every", type=int, default=100)

    parser.add_argument("--reset_x", type=float, default=0.45)
    parser.add_argument("--reset_y", type=float, default=0.00)
    parser.add_argument("--reset_z", type=float, default=0.40)
    parser.add_argument("--start_x", type=float, default=0.45)
    parser.add_argument("--start_y", type=float, default=0.20)
    parser.add_argument("--start_z", type=float, default=0.50)

    parser.add_argument("--phase", type=float, default=0.0)
    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--randomize_direction", action="store_true")

    parser.add_argument("--cx", type=float, default=0.45)
    parser.add_argument("--cy", type=float, default=-0.10)
    parser.add_argument("--cz", type=float, default=0.50)
    parser.add_argument("--rx", type=float, default=0.25)
    parser.add_argument("--ry", type=float, default=0.30)
    parser.add_argument("--signed_speed", type=float, default=0.8)

    parser.add_argument("--rx_min", type=float, default=0.05)
    parser.add_argument("--rx_max", type=float, default=0.20)
    parser.add_argument("--ry_min", type=float, default=0.10)
    parser.add_argument("--ry_max", type=float, default=0.30)
    parser.add_argument("--speed_min", type=float, default=0.4)
    parser.add_argument("--speed_max", type=float, default=0.8)

    parser.add_argument("--obstacle_radius", type=float, default=0.008)
    parser.add_argument("--obstacle_radius_min", type=float, default=0.008)
    parser.add_argument("--obstacle_radius_max", type=float, default=0.015)
    parser.add_argument("--fixed_obstacle", action="store_true")
    parser.add_argument("--obstacle_x", type=float, default=0.45)
    parser.add_argument("--obstacle_y", type=float, default=0.12)
    parser.add_argument("--obstacle_z", type=float, default=0.52)
    parser.add_argument("--obstacle_start_clearance", type=float, default=0.12)
    parser.add_argument("--obstacle_y_margin", type=float, default=0.03)
    parser.add_argument("--obstacle_y_clearance", type=float, default=0.05)
    parser.add_argument("--obstacle_x_margin", type=float, default=0.03)
    parser.add_argument("--obstacle_z_offset", type=float, default=0.0)
    parser.add_argument("--obstacle_near_traj_prob", type=float, default=0.9)
    parser.add_argument("--obstacle_near_traj_x_std", type=float, default=0.008)
    parser.add_argument("--obstacle_near_traj_y_std", type=float, default=0.008)

    parser.add_argument("--variants_per_collection", type=int, default=8)

    parser.add_argument("--bypass_half_width_min", type=int, default=20)
    parser.add_argument("--bypass_half_width_max", type=int, default=40)

    parser.add_argument("--bypass_clearance_min", type=float, default=0.010)
    parser.add_argument("--bypass_clearance_max", type=float, default=0.080)

    parser.add_argument("--bypass_longitudinal_shift", type=float, default=0.10)

    parser.add_argument("--bypass_bulge_min", type=float, default=0.18)
    parser.add_argument("--bypass_bulge_max", type=float, default=0.55)

    parser.add_argument("--bypass_handle_min", type=float, default=0.015)

    parser.add_argument("--bypass_lateral_min", type=float, default=0.020)
    parser.add_argument("--bypass_lateral_max", type=float, default=0.035)

    parser.add_argument("--bypass_pocket_pull_min", type=float, default=0.20)
    parser.add_argument("--bypass_pocket_pull_max", type=float, default=0.60)

    parser.add_argument("--bypass_hard_margin", type=float, default=0.008)
    parser.add_argument("--bypass_smooth_passes", type=int, default=8)
    parser.add_argument("--bypass_smooth_alpha", type=float, default=0.18)

    parser.add_argument("--max_pos_step", type=float, default=0.5)
    parser.add_argument("--max_plan_steps", type=int, default=4000)

    parser.add_argument("--return_tolerance", type=float, default=0.02)
    parser.add_argument("--min_return_progress_ratio", type=float, default=0.90)
    parser.add_argument("--max_extra_return_steps", type=int, default=250)

    parser.add_argument("--live_plot", action="store_true")
    parser.add_argument("--live_plot_hz", type=float, default=20.0)
    parser.add_argument("--live_plot_trail_len", type=int, default=300)
    parser.add_argument("--plot_x_min", type=float, default=0.15)
    parser.add_argument("--plot_x_max", type=float, default=0.75)
    parser.add_argument("--plot_y_min", type=float, default=-0.5)
    parser.add_argument("--plot_y_max", type=float, default=0.5)

    parser.add_argument("--settle_timeout", type=float, default=2.0)
    parser.add_argument("--settle_stable_steps", type=int, default=10)
    parser.add_argument("--settle_pos_tol", type=float, default=0.008)
    parser.add_argument("--settle_lin_vel_tol", type=float, default=0.02)

    args, _ = parser.parse_known_args()

    if args.obstacle_radius_min > args.obstacle_radius_max:
        args.obstacle_radius_min, args.obstacle_radius_max = args.obstacle_radius_max, args.obstacle_radius_min
    if args.obstacle_radius_min == args.obstacle_radius_max == 0.01 and args.obstacle_radius != 0.01:
        args.obstacle_radius_min = args.obstacle_radius
        args.obstacle_radius_max = args.obstacle_radius

    rng = np.random.default_rng(args.seed)

    rospy.init_node("gen3_figure8_obstacle_collect")
    rospy.Subscriber(EE_TOPIC, Float64MultiArray, ee_cb, queue_size=100)
    pub = rospy.Publisher(TARGET_TOPIC, Float64MultiArray, queue_size=10)
    obstacle_pub = rospy.Publisher(OBSTACLE_TOPIC, Float64MultiArray, queue_size=10)

    rate = rospy.Rate(args.hz)
    dt = 1.0 / args.hz

    while not rospy.is_shutdown() and ee_msg is None:
        rate.sleep()

    live_plot = None
    if args.live_plot:
        live_plot = LiveXYPlot(
            trail_len=args.live_plot_trail_len,
            xlim=(args.plot_x_min, args.plot_x_max),
            ylim=(args.plot_y_min, args.plot_y_max),
        )

    observations, actions, next_observations = [], [], []
    terminals, timeouts, episode_ends = [], [], []
    timestamps, episode_ids, episode_steps = [], [], []
    figure8_params, obstacle_params = [], []

    fixed_reset_T = make_transform(args.reset_x, args.reset_y, args.reset_z)
    base_collection = None
    last_plot_t = 0.0

    try:
        for ep in range(args.num_episodes):
            if rospy.is_shutdown():
                break

            variant_idx = ep % args.variants_per_collection
            if base_collection is None or variant_idx == 0:
                base_collection = sample_base_collection(args, rng)
                side_schedule = [
                    variant_side_profile(i, args.variants_per_collection)[1]
                    for i in range(args.variants_per_collection)
                ]
                print(
                    "[collection] obstacle="
                    f"({base_collection['obstacle_x']:.3f}, {base_collection['obstacle_y']:.3f}, {base_collection['obstacle_z']:.3f}), "
                    f"radius={base_collection['obstacle_radius']:.3f}, "
                    f"variant_side_schedule={side_schedule}"
                )

            p = dict(base_collection)
            obstacle_xyz = np.array([p["obstacle_x"], p["obstacle_y"], p["obstacle_z"]], dtype=np.float32)

            nominal_xyz, planned_xyz, bypass_info = build_episode_plan(p, args, dt, variant_idx, rng)

            start_target_xyz = planned_xyz[0].copy()
            end_target_xyz = planned_xyz[-1].copy()
            nominal_steps = len(nominal_xyz)
            min_return_step = int(args.min_return_progress_ratio * nominal_steps)
            hard_max_steps = len(planned_xyz) + args.max_extra_return_steps

            print(
                f"[episode {ep+1}/{args.num_episodes}] "
                f"variant={variant_idx+1}/{args.variants_per_collection}, "
                f"avoid_side={bypass_info['side']}, "
                f"clearance={bypass_info['clearance']:.3f}, "
                f"long_shift={bypass_info['long_shift']:+.3f}, "
                f"bulge={bypass_info['bulge']:.3f}, "
                f"pull={bypass_info['pull']:.3f}, "
                f"half_w={bypass_info['half_w']}, "
                f"rx={p['rx']:.3f}, ry={p['ry']:.3f}, speed={p['signed_speed']:.3f}, "
                f"obstacle=({p['obstacle_x']:.3f}, {p['obstacle_y']:.3f}, {p['obstacle_z']:.3f})"
            )

            publish_obstacle(obstacle_pub, obstacle_xyz, p["obstacle_radius"])

            if live_plot is not None:
                live_plot.set_paths(nominal_xyz, planned_xyz)

            wait_for_settle(pub, rate, fixed_reset_T, args)
            wait_for_settle(pub, rate, make_transform(*start_target_xyz), args)

            prev_xyz_cmd = None
            curr_pos, curr_time, curr_step = None, None, None

            for step in range(hard_max_steps + 1):
                if rospy.is_shutdown():
                    break

                target_xyz = planned_xyz[min(step, len(planned_xyz) - 1)].copy()
                if prev_xyz_cmd is None:
                    prev_xyz_cmd = target_xyz.copy()
                target_xyz = limit_position_step(prev_xyz_cmd, target_xyz, args.max_pos_step)
                prev_xyz_cmd = target_xyz.copy()

                T_target = make_transform(*target_xyz)
                publish_target(pub, T_target)
                publish_obstacle(obstacle_pub, obstacle_xyz, p["obstacle_radius"])

                if ee_msg is None:
                    rate.sleep()
                    continue

                now = rospy.Time.now().to_sec()
                next_pos = parse_ee_position(ee_msg)
                done = should_end_episode(step, next_pos, end_target_xyz, min_return_step, args.return_tolerance)
                timeout = step >= hard_max_steps

                if live_plot is not None:
                    now_plot = time.time()
                    if now_plot - last_plot_t >= 1.0 / max(args.live_plot_hz, 1e-6):
                        live_plot.update(next_pos, obstacle_xyz, p["obstacle_radius"], target_xyz)
                        last_plot_t = now_plot

                if curr_pos is None:
                    curr_pos, curr_time, curr_step = next_pos.copy(), now, step
                else:
                    observations.append(curr_pos.copy())
                    next_observations.append(next_pos.copy())
                    actions.append((next_pos - curr_pos).astype(np.float32))
                    terminals.append(done)
                    timeouts.append(timeout and not done)
                    timestamps.append(curr_time)
                    episode_ids.append(ep)
                    episode_steps.append(curr_step)

                    figure8_params.append(
                        np.array([p["cx"], p["cy"], p["cz"], p["rx"], p["ry"], p["signed_speed"]], dtype=np.float32)
                    )
                    obstacle_params.append(
                        np.array([p["obstacle_x"], p["obstacle_y"], p["obstacle_z"], p["obstacle_radius"]], dtype=np.float32)
                    )

                    curr_pos, curr_time, curr_step = next_pos.copy(), now, step

                rate.sleep()

                if done or timeout:
                    break

            episode_ends.append(len(observations))

            if live_plot is not None:
                live_plot.reset_episode()

            if (ep + 1) % args.save_every == 0:
                base, ext = os.path.splitext(args.save_path)
                ckpt_path = f"{base}_ep{ep + 1}{ext}"
                save_dataset(
                    ckpt_path,
                    observations, actions, next_observations,
                    terminals, timeouts, episode_ends,
                    timestamps, episode_ids, episode_steps,
                    figure8_params, obstacle_params,
                )
    finally:
        if live_plot is not None:
            live_plot.close()

    save_dataset(
        args.save_path,
        observations, actions, next_observations,
        terminals, timeouts, episode_ends,
        timestamps, episode_ids, episode_steps,
        figure8_params, obstacle_params,
    )


if __name__ == "__main__":
    main()