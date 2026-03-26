#!/usr/bin/env python3
import argparse
import os
import time

import numpy as np
import rospy
from std_msgs.msg import Float64MultiArray


EE_TOPIC = "/gen3_2f/robot_ee_pose"
TARGET_TOPIC = "/gen3_2f/robot_target"
OBSTACLE_TOPIC = "/gen3_2f/human_state"

ee_msg = None


class LiveYZPlot:
    def __init__(self, trail_len=300, xlim=(-0.5, 0.5), ylim=(0.2, 0.9)):
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        self.plt = plt
        self.Circle = Circle
        self.trail_len = int(trail_len)
        self.trail_y = []
        self.trail_z = []

        self.plt.ion()
        self.fig, self.ax = self.plt.subplots(figsize=(6, 6))
        self.ax.set_title("Gen3 EE/Obstacle in YZ Plane")
        self.ax.set_xlabel("Y (m)")
        self.ax.set_ylabel("Z (m)")
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(*ylim)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.grid(True, alpha=0.3)

        (self.ee_point,) = self.ax.plot([], [], "bo", ms=6, label="EE")
        (self.ee_trail,) = self.ax.plot([], [], "b-", lw=1.0, alpha=0.5, label="EE trail")
        (self.target_point,) = self.ax.plot([], [], "go", ms=5, alpha=0.8, label="Target")
        (self.nominal_traj,) = self.ax.plot([], [], "k--", lw=1.2, alpha=0.8, label="Nominal traj")
        self.obstacle_circle = self.Circle((0.0, 0.0), 0.05, fill=False, color="r", lw=2.0, label="Obstacle")
        self.ax.add_patch(self.obstacle_circle)
        self.ax.legend(loc="upper right")

        self.fig.tight_layout()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def update(self, ee_xyz, obstacle_xyz, obstacle_radius, target_xyz=None):
        y, z = float(ee_xyz[1]), float(ee_xyz[2])
        self.trail_y.append(y)
        self.trail_z.append(z)
        if len(self.trail_y) > self.trail_len:
            self.trail_y = self.trail_y[-self.trail_len :]
            self.trail_z = self.trail_z[-self.trail_len :]

        self.ee_point.set_data([y], [z])
        self.ee_trail.set_data(self.trail_y, self.trail_z)

        oy, oz = float(obstacle_xyz[1]), float(obstacle_xyz[2])
        self.obstacle_circle.center = (oy, oz)
        self.obstacle_circle.radius = float(obstacle_radius)

        if target_xyz is not None:
            self.target_point.set_data([float(target_xyz[1])], [float(target_xyz[2])])

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def close(self):
        self.plt.ioff()
        self.plt.close(self.fig)

    def set_nominal_trajectory(self, y_seq, z_seq):
        self.nominal_traj.set_data(y_seq, z_seq)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def reset_episode(self):
        self.trail_y = []
        self.trail_z = []
        self.ee_point.set_data([], [])
        self.ee_trail.set_data([], [])
        self.target_point.set_data([], [])
        self.nominal_traj.set_data([], [])
        self.obstacle_circle.radius = 0.0
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def ee_cb(msg):
    global ee_msg
    ee_msg = msg


def make_transform(x, y, z, R=None):
    T = np.eye(4, dtype=np.float32)
    if R is not None:
        T[:3, :3] = R.astype(np.float32)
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
    # TeleopTask callback reads xyz at indices [1:4] with a stride of 7 per obstacle.
    msg.data = [
        float(obstacle_radius),
        float(obstacle_xyz[0]),
        float(obstacle_xyz[1]),
        float(obstacle_xyz[2]),
        0.0,
        0.0,
        0.0,
    ]
    pub.publish(msg)


def parse_ee_position(msg):
    arr = np.asarray(msg.data, dtype=np.float32)
    if arr.shape[0] < 3:
        raise ValueError(f"robot_ee_pose has {arr.shape[0]} values, expected at least 3")
    return arr[:3].copy()


def figure8_transform(t, center, ry, rz, signed_speed, phase=0.0):
    cx, cy, cz = center
    s = signed_speed * t + phase

    x = cx
    y = cy + ry * np.cos(s) / (1.0 + np.sin(s) ** 2)
    z = cz + 2.0 * rz * np.sin(s) * np.cos(s) / (1.0 + np.sin(s) ** 2)
    return make_transform(x, y, z, R=np.eye(3, dtype=np.float32))


def unit_vector(vec):
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        return np.zeros_like(vec)
    return vec / norm


def apply_obstacle_avoidance(
    base_xyz,
    obstacle_xyz,
    safety_radius,
    t,
    profile,
):
    if not profile.get("active", False):
        return base_xyz.copy(), 0.0

    period = profile["period"]
    sigma = max(profile["sigma"], 1e-6)
    phase_delta = ((t - profile["t_star"] + 0.5 * period) % period) - 0.5 * period
    influence_ratio = float(np.exp(-0.5 * (phase_delta / sigma) ** 2))

    adjusted = base_xyz.copy()
    adjusted[1:3] = adjusted[1:3] + profile["detour_yz"] * influence_ratio

    # Hard safety fallback in case tracking lag penetrates the obstacle.
    delta = adjusted - obstacle_xyz
    dist = np.linalg.norm(delta)
    if dist < safety_radius:
        radial = unit_vector(delta)
        if np.linalg.norm(radial) < 1e-8:
            radial = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        # Soft fallback to avoid large visual spikes near obstacle boundary.
        adjusted = adjusted + radial * (safety_radius - dist + 0.003)

    return adjusted, influence_ratio


def build_preplanned_avoidance_profile(p, args):
    speed = abs(float(p["signed_speed"]))
    if speed < 1e-8:
        return {"active": False, "period": 1.0, "t_star": 0.0, "sigma": 1.0, "detour_yz": np.zeros(2, dtype=np.float32), "min_dist": np.inf}

    period = 2.0 * np.pi / speed
    n = max(int(args.preplan_samples), 128)
    ts = np.linspace(0.0, period, n, endpoint=False, dtype=np.float32)

    path_xyz = np.zeros((n, 3), dtype=np.float32)
    for i, ti in enumerate(ts):
        Ti = figure8_transform(
            t=float(ti),
            center=(p["cx"], p["cy"], p["cz"]),
            ry=p["ry"],
            rz=p["rz"],
            signed_speed=p["signed_speed"],
            phase=args.phase,
        )
        path_xyz[i] = Ti[:3, 3]

    obstacle_xyz = np.array([p["obstacle_x"], p["obstacle_y"], p["obstacle_z"]], dtype=np.float32)
    dist = np.linalg.norm(path_xyz - obstacle_xyz[None, :], axis=1)
    i_star = int(np.argmin(dist))
    t_star = float(ts[i_star])
    min_dist = float(dist[i_star])
    hit_xyz = path_xyz[i_star]

    safety_radius = float(p["obstacle_radius"])
    influence_radius_eff = safety_radius + max(float(args.obstacle_influence_radius), 0.0)
    clearance_target = influence_radius_eff + max(float(args.preplan_clearance_extra), 0.0)
    if min_dist >= influence_radius_eff:
        return {
            "active": False,
            "period": period,
            "t_star": t_star,
            "sigma": max(args.preplan_sigma_ratio * period, 1e-3),
            "detour_yz": np.zeros(2, dtype=np.float32),
            "min_dist": min_dist,
        }

    radial_yz = hit_xyz[1:3] - obstacle_xyz[1:3]
    radial_norm = np.linalg.norm(radial_yz)
    if radial_norm < 1e-8:
        radial_yz = np.array([1.0, 0.0], dtype=np.float32)
    else:
        radial_yz = radial_yz / radial_norm

    tangent_yz = np.array([-radial_yz[1], radial_yz[0]], dtype=np.float32)
    tangent_yz = unit_vector(tangent_yz)

    # Keep detour close to the nominal path: just enough radial clearance plus
    # a small tangential component for smooth bypassing.
    radial_push = max(clearance_target - min_dist, 0.0) + max(float(args.preplan_radial_extra), 0.0)
    overlap_ratio = np.clip(radial_push / max(influence_radius_eff, 1e-6), 0.0, 1.0)
    lateral_push = float(p["avoid_direction"]) * float(args.avoid_lateral_gain) * overlap_ratio
    detour_yz = radial_yz * radial_push + tangent_yz * lateral_push

    # Hard cap on total bypass magnitude to prevent over-deviation from figure-8.
    detour_cap = max(
        max(float(args.max_detour_scale), 0.0) * max(influence_radius_eff, 1e-6),
        max(float(args.min_detour_cap_abs), 0.0),
    )
    detour_norm = np.linalg.norm(detour_yz)
    if detour_norm > detour_cap:
        detour_yz = detour_yz / detour_norm * detour_cap

    return {
        "active": True,
        "period": period,
        "t_star": t_star,
        "sigma": max(args.preplan_sigma_ratio * period, 1e-3),
        "detour_yz": detour_yz.astype(np.float32),
        "min_dist": min_dist,
    }


def build_nominal_yz_trajectory(p, args, num_samples):
    speed = abs(float(p["signed_speed"]))
    if speed < 1e-8:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    period = 2.0 * np.pi / speed
    n = max(int(num_samples), 64)
    ts = np.linspace(0.0, period, n, endpoint=False, dtype=np.float32)
    ys = np.zeros(n, dtype=np.float32)
    zs = np.zeros(n, dtype=np.float32)

    for i, ti in enumerate(ts):
        Ti = figure8_transform(
            t=float(ti),
            center=(p["cx"], p["cy"], p["cz"]),
            ry=p["ry"],
            rz=p["rz"],
            signed_speed=p["signed_speed"],
            phase=args.phase,
        )
        ys[i] = Ti[1, 3]
        zs[i] = Ti[2, 3]

    return ys, zs


def limit_position_step(prev_xyz_cmd, target_xyz, max_step):
    delta = target_xyz - prev_xyz_cmd
    dist = np.linalg.norm(delta)
    if dist > max_step and dist > 1e-12:
        delta = delta / dist * max_step
    return prev_xyz_cmd + delta


def sample_obstacle_params(args, rng, traj_params):
    sampled_radius = rng.uniform(args.obstacle_radius_min, args.obstacle_radius_max)

    if args.fixed_obstacle:
        return {
            "obstacle_x": args.obstacle_x,
            "obstacle_y": args.obstacle_y,
            "obstacle_z": args.obstacle_z,
            "obstacle_radius": sampled_radius,
        }

    cx = traj_params["cx"]
    cy = traj_params["cy"]
    cz = traj_params["cz"]
    ry = traj_params["ry"]
    rz = traj_params["rz"]
    signed_speed = traj_params["signed_speed"]

    y_min = cy - args.obstacle_y_margin
    y_max = cy + ry - args.obstacle_y_clearance
    z_min = cz - args.obstacle_z_margin
    z_max = cz + rz + args.obstacle_z_margin

    for _ in range(256):
        obstacle_x = cx

        if rng.uniform(0.0, 1.0) < args.obstacle_near_traj_prob:
            # Sample a point on nominal figure-8, then perturb slightly.
            s = rng.uniform(0.0, 2.0 * np.pi)
            y_nom = cy + ry * np.cos(s) / (1.0 + np.sin(s) ** 2)
            z_nom = cz + 2.0 * rz * np.sin(s) * np.cos(s) / (1.0 + np.sin(s) ** 2)
            obstacle_y = y_nom + rng.normal(0.0, args.obstacle_near_traj_y_std)
            obstacle_z = z_nom + rng.normal(0.0, args.obstacle_near_traj_z_std)
            obstacle_y = float(np.clip(obstacle_y, y_min, y_max))
            obstacle_z = float(np.clip(obstacle_z, z_min, z_max))
        else:
            obstacle_y = rng.uniform(y_min, y_max)
            obstacle_z = rng.uniform(z_min, z_max)

        start_xyz = np.array([args.start_x, args.start_y, args.start_z], dtype=np.float32)
        obstacle_xyz = np.array([obstacle_x, obstacle_y, obstacle_z], dtype=np.float32)
        if np.linalg.norm(start_xyz - obstacle_xyz) >= args.obstacle_start_clearance:
            return {
                "obstacle_x": obstacle_x,
                "obstacle_y": obstacle_y,
                "obstacle_z": obstacle_z,
                "obstacle_radius": sampled_radius,
            }

    raise RuntimeError("Failed to sample a valid obstacle away from the trajectory start pose.")


def sample_episode_params(args, rng):
    direction = 1.0
    if args.randomize_direction:
        direction = rng.choice([-1.0, 1.0])
    elif args.signed_speed < 0:
        direction = -1.0

    avoid_direction = rng.choice([-1.0, 1.0])

    if args.randomize:
        speed_mag = rng.uniform(args.speed_min, args.speed_max)
        ry = rng.uniform(args.ry_min, args.ry_max)
        rz = rng.uniform(args.rz_min, args.rz_max)

        cx = args.start_x
        cy = args.start_y - ry
        cz = args.start_z - rz
    else:
        speed_mag = abs(args.signed_speed)
        cx = args.cx
        cy = args.cy
        cz = args.cz
        ry = args.ry
        rz = args.rz

    params = {
        "cx": cx,
        "cy": cy,
        "cz": cz,
        "ry": ry,
        "rz": rz,
        "signed_speed": direction * speed_mag,
        "avoid_direction": avoid_direction,
    }
    params.update(sample_obstacle_params(args, rng, params))
    return params


def wait_for_settle(pub, rate, target_T, args):
    global ee_msg

    target_pos = target_T[:3, 3].copy()
    stable_count = 0
    start_time = rospy.Time.now().to_sec()

    prev_pos = None
    prev_time = None

    while not rospy.is_shutdown():
        now = rospy.Time.now().to_sec()
        publish_target(pub, target_T)

        if ee_msg is None:
            rate.sleep()
            continue

        curr_pos = parse_ee_position(ee_msg)
        pos_err = np.linalg.norm(curr_pos - target_pos)
        if prev_pos is None or prev_time is None:
            lin_speed = np.inf
        else:
            dt = max(now - prev_time, 1e-6)
            lin_speed = np.linalg.norm((curr_pos - prev_pos) / dt)

        settled = (pos_err < args.settle_pos_tol) and (lin_speed < args.settle_lin_vel_tol)
        stable_count = stable_count + 1 if settled else 0

        if stable_count >= args.settle_stable_steps:
            return True

        if now - start_time > args.settle_timeout:
            rospy.logwarn(
                f"Settle timeout: pos_err={pos_err:.4f}, lin_speed={lin_speed:.4f}"
            )
            return False

        prev_pos = curr_pos.copy()
        prev_time = now
        rate.sleep()

    return False


def save_dataset(
    save_path,
    observations,
    actions,
    next_observations,
    terminals,
    timeouts,
    episode_ends,
    timestamps,
    episode_ids,
    episode_steps,
    figure8_params,
    obstacle_params,
):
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
    print(f"observations:      {np.asarray(observations).shape}")
    print(f"actions:           {np.asarray(actions).shape}")
    print(f"next_observations: {np.asarray(next_observations).shape}")
    print(f"episode_ends:      {np.asarray(episode_ends).shape}")
    print(f"figure8_params:    {np.asarray(figure8_params).shape}")
    print(f"obstacle_params:   {np.asarray(obstacle_params).shape}")


def checkpoint_save(
    args,
    observations,
    actions,
    next_observations,
    terminals,
    timeouts,
    episode_ends,
    timestamps,
    episode_ids,
    episode_steps,
    figure8_params,
    obstacle_params,
    ep,
):
    base = os.path.splitext(args.save_path)[0]
    ckpt_path = f"{base}_ep{ep}.npz"

    print(f"\nCheckpoint saving at episode {ep} -> {ckpt_path}")
    save_dataset(
        save_path=ckpt_path,
        observations=observations,
        actions=actions,
        next_observations=next_observations,
        terminals=terminals,
        timeouts=timeouts,
        episode_ends=episode_ends,
        timestamps=timestamps,
        episode_ids=episode_ids,
        episode_steps=episode_steps,
        figure8_params=figure8_params,
        obstacle_params=obstacle_params,
    )


def load_resume_buffers(resume_npz):
    if not os.path.exists(resume_npz):
        raise RuntimeError(f"resume_npz not found: {resume_npz}")

    d = np.load(resume_npz)
    required = [
        "observations",
        "actions",
        "next_observations",
        "terminals",
        "timeouts",
        "episode_ends",
        "timestamps",
        "episode_ids",
        "episode_steps",
        "figure8_params",
        "obstacle_params",
    ]
    for key in required:
        if key not in d:
            raise RuntimeError(f"resume_npz missing key: {key}")

    buffers = {
        "observations": d["observations"].astype(np.float32).tolist(),
        "actions": d["actions"].astype(np.float32).tolist(),
        "next_observations": d["next_observations"].astype(np.float32).tolist(),
        "terminals": d["terminals"].astype(bool).tolist(),
        "timeouts": d["timeouts"].astype(bool).tolist(),
        "episode_ends": d["episode_ends"].astype(np.int64).tolist(),
        "timestamps": d["timestamps"].astype(np.float64).tolist(),
        "episode_ids": d["episode_ids"].astype(np.int64).tolist(),
        "episode_steps": d["episode_steps"].astype(np.int64).tolist(),
        "figure8_params": d["figure8_params"].astype(np.float32).tolist(),
        "obstacle_params": d["obstacle_params"].astype(np.float32).tolist(),
    }

    if len(buffers["episode_ends"]) > 0:
        last_episode_id = int(np.max(d["episode_ids"]))
        start_episode = last_episode_id + 1
    else:
        start_episode = 0

    print(f"Resumed from: {resume_npz}")
    print(f"Existing transitions: {len(buffers['observations'])}")
    print(f"Existing episodes:    {len(buffers['episode_ends'])}")
    print(f"Next episode index:   {start_episode}")
    return buffers, start_episode


def init_empty_buffers():
    return {
        "observations": [],
        "actions": [],
        "next_observations": [],
        "terminals": [],
        "timeouts": [],
        "episode_ends": [],
        "timestamps": [],
        "episode_ids": [],
        "episode_steps": [],
        "figure8_params": [],
        "obstacle_params": [],
    }, 0


def build_target_with_obstacle(t, p, args, profile):
    target_T = figure8_transform(
        t=t,
        center=(p["cx"], p["cy"], p["cz"]),
        ry=p["ry"],
        rz=p["rz"],
        signed_speed=p["signed_speed"],
        phase=args.phase,
    )
    base_xyz = target_T[:3, 3].copy()
    obstacle_xyz = np.array(
        [p["obstacle_x"], p["obstacle_y"], p["obstacle_z"]], dtype=np.float32
    )
    adjusted_xyz, influence_ratio = apply_obstacle_avoidance(
        base_xyz=base_xyz,
        obstacle_xyz=obstacle_xyz,
        safety_radius=p["obstacle_radius"],
        t=t,
        profile=profile,
    )
    target_T[:3, 3] = adjusted_xyz
    return target_T, influence_ratio


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save_path",
        type=str,
        default="/home/patricia/Desktop/Learn/projects/diffusion-koopman/spark/data/figure8_obstacle/kinova_gen3_figure8_obstacle_avoid_pos_delta.npz",
    )
    parser.add_argument("--resume_npz", type=str, default=None)
    parser.add_argument("--save_every", type=int, default=50)

    parser.add_argument("--hz", type=float, default=50.0)
    parser.add_argument("--num_episodes", type=int, default=503)
    parser.add_argument("--steps_per_episode", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)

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
    parser.add_argument("--ry", type=float, default=0.30)
    parser.add_argument("--rz", type=float, default=0.25)
    parser.add_argument("--signed_speed", type=float, default=0.8)

    parser.add_argument("--ry_min", type=float, default=0.10)
    parser.add_argument("--ry_max", type=float, default=0.30)
    parser.add_argument("--rz_min", type=float, default=0.05)
    parser.add_argument("--rz_max", type=float, default=0.20)
    parser.add_argument("--speed_min", type=float, default=0.4)
    parser.add_argument("--speed_max", type=float, default=0.8)

    parser.add_argument("--obstacle_radius", type=float, default=0.008)
    parser.add_argument("--obstacle_radius_min", type=float, default=0.008)
    parser.add_argument("--obstacle_radius_max", type=float, default=0.015)
    parser.add_argument("--fixed_obstacle", action="store_true")
    parser.add_argument("--obstacle_x", type=float, default=0.45)
    parser.add_argument("--obstacle_y", type=float, default=0.12)
    parser.add_argument("--obstacle_z", type=float, default=0.52)
    parser.add_argument(
        "--obstacle_influence_radius",
        type=float,
        default=0.005,
        help="Extra influence margin added to obstacle radius (effective = obstacle_radius + margin).",
    )
    parser.add_argument("--obstacle_start_clearance", type=float, default=0.12)
    parser.add_argument("--obstacle_y_margin", type=float, default=0.03)
    parser.add_argument("--obstacle_y_clearance", type=float, default=0.05)
    parser.add_argument("--obstacle_z_margin", type=float, default=0.03)
    parser.add_argument("--obstacle_near_traj_prob", type=float, default=0.9)
    parser.add_argument("--obstacle_near_traj_y_std", type=float, default=0.008)
    parser.add_argument("--obstacle_near_traj_z_std", type=float, default=0.008)
    parser.add_argument("--avoid_lateral_gain", type=float, default=0.15)
    parser.add_argument("--avoid_radial_gain", type=float, default=0.1)
    parser.add_argument("--preplan_samples", type=int, default=800)
    parser.add_argument("--preplan_sigma_ratio", type=float, default=0.08)
    parser.add_argument("--preplan_radial_extra", type=float, default=0.001)
    parser.add_argument(
        "--preplan_clearance_extra",
        type=float,
        default=0.05,
        help="Extra clearance ring outside (obstacle_radius + obstacle_influence_radius).",
    )
    parser.add_argument(
        "--max_detour_scale",
        type=float,
        default=1.5,
        help="Maximum detour magnitude as a fraction of (obstacle_radius + obstacle_influence_radius).",
    )
    parser.add_argument(
        "--min_detour_cap_abs",
        type=float,
        default=0.05,
        help="Minimum absolute detour cap in meters, independent of obstacle size.",
    )

    parser.add_argument("--max_pos_step", type=float, default=0.01)
    parser.add_argument("--live_plot", action="store_true")
    parser.add_argument("--live_plot_hz", type=float, default=20.0)
    parser.add_argument("--live_plot_trail_len", type=int, default=300)
    parser.add_argument("--live_plot_nominal_samples", type=int, default=400)
    parser.add_argument("--plot_y_min", type=float, default=-0.5)
    parser.add_argument("--plot_y_max", type=float, default=0.5)
    parser.add_argument("--plot_z_min", type=float, default=0.2)
    parser.add_argument("--plot_z_max", type=float, default=0.9)

    parser.add_argument("--settle_timeout", type=float, default=8.0)
    parser.add_argument("--settle_stable_steps", type=int, default=10)
    parser.add_argument("--settle_pos_tol", type=float, default=0.008)
    parser.add_argument("--settle_lin_vel_tol", type=float, default=0.02)

    args, _ = parser.parse_known_args()
    if args.obstacle_radius_min > args.obstacle_radius_max:
        args.obstacle_radius_min, args.obstacle_radius_max = (
            args.obstacle_radius_max,
            args.obstacle_radius_min,
        )
    args.obstacle_near_traj_prob = float(np.clip(args.obstacle_near_traj_prob, 0.0, 1.0))
    # Backward compatibility: allow fixed radius through --obstacle_radius.
    if args.obstacle_radius_min == args.obstacle_radius_max == 0.01 and args.obstacle_radius != 0.01:
        args.obstacle_radius_min = args.obstacle_radius
        args.obstacle_radius_max = args.obstacle_radius

    rng = np.random.default_rng(args.seed)

    rospy.init_node("gen3_figure8_obstacle_avoid_collect_pos_delta")
    rospy.Subscriber(EE_TOPIC, Float64MultiArray, ee_cb, queue_size=100)
    pub = rospy.Publisher(TARGET_TOPIC, Float64MultiArray, queue_size=10)
    obstacle_pub = rospy.Publisher(OBSTACLE_TOPIC, Float64MultiArray, queue_size=10)

    rate = rospy.Rate(args.hz)
    dt_nominal = 1.0 / args.hz

    print(f"Waiting for {EE_TOPIC} ...")
    while not rospy.is_shutdown() and ee_msg is None:
        rate.sleep()

    if args.resume_npz is not None:
        buffers, start_episode = load_resume_buffers(args.resume_npz)
    else:
        buffers, start_episode = init_empty_buffers()

    observations = buffers["observations"]
    actions = buffers["actions"]
    next_observations = buffers["next_observations"]
    terminals = buffers["terminals"]
    timeouts = buffers["timeouts"]
    episode_ends = buffers["episode_ends"]
    timestamps = buffers["timestamps"]
    episode_ids = buffers["episode_ids"]
    episode_steps = buffers["episode_steps"]
    figure8_params_per_transition = buffers["figure8_params"]
    obstacle_params_per_transition = buffers["obstacle_params"]

    if start_episode >= args.num_episodes:
        print(
            f"Nothing to do: start_episode={start_episode} >= num_episodes={args.num_episodes}"
        )
        save_dataset(
            save_path=args.save_path,
            observations=observations,
            actions=actions,
            next_observations=next_observations,
            terminals=terminals,
            timeouts=timeouts,
            episode_ends=episode_ends,
            timestamps=timestamps,
            episode_ids=episode_ids,
            episode_steps=episode_steps,
            figure8_params=figure8_params_per_transition,
            obstacle_params=obstacle_params_per_transition,
        )
        return

    fixed_reset_T = make_transform(
        args.reset_x, args.reset_y, args.reset_z, R=np.eye(3, dtype=np.float32)
    )

    print(
        f"Start collection: episodes={args.num_episodes}, "
        f"resume_from={start_episode}, "
        f"steps_per_episode={args.steps_per_episode}, "
        f"randomize={args.randomize}, save_every={args.save_every}"
    )

    live_plot = None
    last_plot_t = 0.0
    if args.live_plot:
        try:
            live_plot = LiveYZPlot(
                trail_len=args.live_plot_trail_len,
                xlim=(args.plot_y_min, args.plot_y_max),
                ylim=(args.plot_z_min, args.plot_z_max),
            )
        except Exception as ex:
            print(f"Live plot disabled: {ex}")
            live_plot = None

    try:
        for ep in range(start_episode, args.num_episodes):
            if rospy.is_shutdown():
                break

            p = sample_episode_params(args, rng)
            profile = build_preplanned_avoidance_profile(p, args)
            obstacle_xyz = np.array(
                [p["obstacle_x"], p["obstacle_y"], p["obstacle_z"]], dtype=np.float32
            )
            if live_plot is not None:
                nom_y, nom_z = build_nominal_yz_trajectory(
                    p, args, args.live_plot_nominal_samples
                )
                live_plot.set_nominal_trajectory(nom_y, nom_z)
            publish_obstacle(obstacle_pub, obstacle_xyz, p["obstacle_radius"])
            print(
                f"[episode {ep+1}/{args.num_episodes}] "
                f"cx={p['cx']:.3f}, cy={p['cy']:.3f}, cz={p['cz']:.3f}, "
                f"ry={p['ry']:.3f}, rz={p['rz']:.3f}, speed={p['signed_speed']:.3f}, "
                f"obstacle=({p['obstacle_x']:.3f}, {p['obstacle_y']:.3f}, {p['obstacle_z']:.3f}), "
                f"radius={p['obstacle_radius']:.3f}, min_nominal_dist={profile['min_dist']:.3f}, "
                f"avoid_direction={int(p['avoid_direction']):+d}"
            )

            reset_ok = wait_for_settle(pub, rate, fixed_reset_T, args)
            if not reset_ok:
                print(f"Episode {ep}: fixed-reset settle timeout; continue anyway.")

            traj_start_T, _ = build_target_with_obstacle(0.0, p, args, profile)
            traj_ok = wait_for_settle(pub, rate, traj_start_T, args)
            if not traj_ok:
                print(f"Episode {ep}: trajectory-start settle timeout; continue anyway.")

            prev_xyz_cmd = None
            curr_pos = None
            curr_time = None
            curr_step = None
            t = 0.0

            for step in range(args.steps_per_episode + 1):
                if rospy.is_shutdown():
                    break

                now = rospy.Time.now().to_sec()
                T_target, influence_ratio = build_target_with_obstacle(t, p, args, profile)

                xyz = T_target[:3, 3].copy()
                if prev_xyz_cmd is None:
                    prev_xyz_cmd = xyz.copy()
                xyz_limited = limit_position_step(prev_xyz_cmd, xyz, max_step=args.max_pos_step)
                T_target[:3, 3] = xyz_limited
                prev_xyz_cmd = xyz_limited.copy()

                publish_target(pub, T_target)
                publish_obstacle(obstacle_pub, obstacle_xyz, p["obstacle_radius"])

                if ee_msg is None:
                    rate.sleep()
                    t += dt_nominal
                    continue

                next_pos = parse_ee_position(ee_msg)

                if live_plot is not None:
                    now_plot = time.time()
                    if now_plot - last_plot_t >= 1.0 / max(args.live_plot_hz, 1e-6):
                        live_plot.update(
                            ee_xyz=next_pos,
                            obstacle_xyz=obstacle_xyz,
                            obstacle_radius=p["obstacle_radius"],
                            target_xyz=xyz_limited,
                        )
                        last_plot_t = now_plot

                if curr_pos is None:
                    curr_pos = next_pos.copy()
                    curr_time = now
                    curr_step = step
                else:
                    obs = curr_pos.copy()
                    nxt = next_pos.copy()
                    act = (nxt - obs).astype(np.float32)

                    observations.append(obs)
                    actions.append(act)
                    next_observations.append(nxt)

                    is_last = step == args.steps_per_episode
                    terminals.append(False)
                    timeouts.append(is_last)
                    timestamps.append(curr_time)
                    episode_ids.append(ep)
                    episode_steps.append(curr_step)

                    figure8_params_per_transition.append(
                        np.array(
                            [
                                p["cx"],
                                p["cy"],
                                p["cz"],
                                p["ry"],
                                p["rz"],
                                p["signed_speed"],
                            ],
                            dtype=np.float32,
                        )
                    )
                    obstacle_params_per_transition.append(
                        np.array(
                            [
                                p["obstacle_x"],
                                p["obstacle_y"],
                                p["obstacle_z"],
                                p["obstacle_radius"],
                            ],
                            dtype=np.float32,
                        )
                    )

                    curr_pos = next_pos.copy()
                    curr_time = now
                    curr_step = step

                t += dt_nominal
                rate.sleep()

            episode_ends.append(len(observations))

            if live_plot is not None:
                live_plot.reset_episode()

            if (ep + 1) % args.save_every == 0:
                checkpoint_save(
                    args,
                    observations,
                    actions,
                    next_observations,
                    terminals,
                    timeouts,
                    episode_ends,
                    timestamps,
                    episode_ids,
                    episode_steps,
                    figure8_params_per_transition,
                    obstacle_params_per_transition,
                    ep + 1,
                )

    except KeyboardInterrupt:
        print("\nKeyboardInterrupt received. Saving current progress...")

    finally:
        if live_plot is not None:
            live_plot.close()

    save_dataset(
        save_path=args.save_path,
        observations=observations,
        actions=actions,
        next_observations=next_observations,
        terminals=terminals,
        timeouts=timeouts,
        episode_ends=episode_ends,
        timestamps=timestamps,
        episode_ids=episode_ids,
        episode_steps=episode_steps,
        figure8_params=figure8_params_per_transition,
        obstacle_params=obstacle_params_per_transition,
    )


if __name__ == "__main__":
    main()
