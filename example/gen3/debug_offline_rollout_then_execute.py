#!/usr/bin/env python3
import argparse
import json
import os
import time

import numpy as np
import rospy
import torch
from std_msgs.msg import Float64MultiArray

from cleandiffuser.diffusion import DiscreteDiffusionSDE
from cleandiffuser.nn_diffusion import JannerUNet1d


EE_TOPIC = "/gen3_2f/robot_ee_pose"
TARGET_TOPIC = "/gen3_2f/robot_target"
OBSTACLE_TOPIC = "/gen3_2f/human_state"


ee_msg = None


class Live3DPlot:
    def __init__(self, trail_len=800):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.trail_len = int(trail_len)
        self.trail = []

        self.plt.ion()
        self.fig = self.plt.figure(figsize=(8, 6))
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.set_title("Debug Offline Plan Then Execute (3D)")
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.set_zlabel("Z (m)")

        (self.ee_line,) = self.ax.plot([], [], [], color="tab:blue", linewidth=1.8, label="EE trail")
        (self.ee_point,) = self.ax.plot([], [], [], "o", color="tab:blue", markersize=6, label="EE")
        (self.start_point,) = self.ax.plot([], [], [], "o", color="tab:purple", markersize=7, label="Start")
        (self.goal_point,) = self.ax.plot([], [], [], "o", color="tab:green", markersize=7, label="Goal")
        (self.target_point,) = self.ax.plot([], [], [], "o", color="tab:cyan", markersize=6, label="Target")
        (self.obstacle_point,) = self.ax.plot([], [], [], "o", color="tab:red", markersize=7, label="Obstacle")

        self._sphere_surface = None
        self.ax.legend(loc="upper left")
        self.fig.tight_layout()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _draw_sphere(self, center_xyz, radius):
        if self._sphere_surface is not None:
            self._sphere_surface.remove()

        u = np.linspace(0.0, 2.0 * np.pi, 24)
        v = np.linspace(0.0, np.pi, 16)
        x = float(center_xyz[0]) + float(radius) * np.outer(np.cos(u), np.sin(v))
        y = float(center_xyz[1]) + float(radius) * np.outer(np.sin(u), np.sin(v))
        z = float(center_xyz[2]) + float(radius) * np.outer(np.ones_like(u), np.cos(v))
        self._sphere_surface = self.ax.plot_surface(x, y, z, color="tab:red", alpha=0.18, linewidth=0.0)

    def _set_axis_limits(self, ee_xyz, start_xyz, goal_xyz, obstacle_xyz, obstacle_radius):
        pts = np.vstack([ee_xyz[None, :], start_xyz[None, :], goal_xyz[None, :], obstacle_xyz[None, :]])
        mins = pts.min(axis=0) - (0.08 + float(obstacle_radius))
        maxs = pts.max(axis=0) + (0.08 + float(obstacle_radius))
        span = np.maximum(maxs - mins, 0.12)
        center = 0.5 * (mins + maxs)
        half = 0.55 * np.max(span)

        self.ax.set_xlim(center[0] - half, center[0] + half)
        self.ax.set_ylim(center[1] - half, center[1] + half)
        self.ax.set_zlim(center[2] - half, center[2] + half)

    def update(self, ee_xyz, start_xyz, goal_xyz, obstacle_xyz, obstacle_radius, target_xyz=None):
        self.trail.append(np.asarray(ee_xyz, dtype=np.float32))
        if len(self.trail) > self.trail_len:
            self.trail = self.trail[-self.trail_len :]

        trail_np = np.asarray(self.trail, dtype=np.float32)
        self.ee_line.set_data(trail_np[:, 0], trail_np[:, 1])
        self.ee_line.set_3d_properties(trail_np[:, 2])

        self.ee_point.set_data([float(ee_xyz[0])], [float(ee_xyz[1])])
        self.ee_point.set_3d_properties([float(ee_xyz[2])])

        self.start_point.set_data([float(start_xyz[0])], [float(start_xyz[1])])
        self.start_point.set_3d_properties([float(start_xyz[2])])

        self.goal_point.set_data([float(goal_xyz[0])], [float(goal_xyz[1])])
        self.goal_point.set_3d_properties([float(goal_xyz[2])])

        self.obstacle_point.set_data([float(obstacle_xyz[0])], [float(obstacle_xyz[1])])
        self.obstacle_point.set_3d_properties([float(obstacle_xyz[2])])

        if target_xyz is None:
            target_xyz = ee_xyz
        self.target_point.set_data([float(target_xyz[0])], [float(target_xyz[1])])
        self.target_point.set_3d_properties([float(target_xyz[2])])

        self._draw_sphere(obstacle_xyz, obstacle_radius)
        self._set_axis_limits(ee_xyz, start_xyz, goal_xyz, obstacle_xyz, obstacle_radius)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def close(self):
        self.plt.ioff()
        self.plt.close(self.fig)

    def reset_trail(self):
        self.trail = []
        self.ee_line.set_data([], [])
        self.ee_line.set_3d_properties([])
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()


def ee_cb(msg):
    global ee_msg
    ee_msg = msg


def set_seed(seed):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_ee_position(msg):
    arr = np.asarray(msg.data, dtype=np.float32)
    if arr.shape[0] < 3:
        raise ValueError(f"robot_ee_pose has {arr.shape[0]} values, expected at least 3")
    return arr[:3].copy()


def make_transform(x, y, z):
    t = np.eye(4, dtype=np.float32)
    t[0, 3] = float(x)
    t[1, 3] = float(y)
    t[2, 3] = float(z)
    return t


def publish_target(pub, target_xyz):
    msg = Float64MultiArray()
    msg.data = make_transform(target_xyz[0], target_xyz[1], target_xyz[2]).reshape(-1).astype(np.float32).tolist()
    pub.publish(msg)


def publish_obstacle(pub, obstacle_xyz, obstacle_radius):
    msg = Float64MultiArray()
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


def wait_for_first_ee(timeout_s):
    start = rospy.Time.now().to_sec()
    while not rospy.is_shutdown():
        if ee_msg is not None:
            return True
        if rospy.Time.now().to_sec() - start > timeout_s:
            return False
        rospy.sleep(0.02)
    return False


def read_start_state(avg_steps, rate_hz):
    samples = []
    rate = rospy.Rate(rate_hz)
    for _ in range(int(avg_steps)):
        if rospy.is_shutdown():
            break
        if ee_msg is not None:
            samples.append(parse_ee_position(ee_msg))
        rate.sleep()

    if len(samples) == 0:
        raise RuntimeError("No EE pose samples received while reading start state")

    return np.mean(np.stack(samples, axis=0), axis=0).astype(np.float32)


def move_to_start_and_wait(target_pub, obstacle_pub, start_xyz, obstacle_xyz, obstacle_radius, rate_hz, tol, stable_steps, timeout):
    rate = rospy.Rate(float(rate_hz))
    stable_count = 0
    t0 = rospy.Time.now().to_sec()

    while not rospy.is_shutdown():
        publish_obstacle(obstacle_pub, obstacle_xyz, obstacle_radius)
        publish_target(target_pub, start_xyz)

        if ee_msg is not None:
            curr = parse_ee_position(ee_msg)
            pos_err = float(np.linalg.norm(curr - start_xyz))
            if pos_err <= float(tol):
                stable_count += 1
            else:
                stable_count = 0

            if stable_count >= int(stable_steps):
                return True

        if rospy.Time.now().to_sec() - t0 > float(timeout):
            return False

        rate.sleep()

    return False


def load_normalizer(path):
    d = np.load(path)
    return {
        "obs_mean": d["obs_mean"].astype(np.float32),
        "obs_std": d["obs_std"].astype(np.float32),
        "act_mean": d["act_mean"].astype(np.float32),
        "act_std": d["act_std"].astype(np.float32),
        "cond_mean": d["cond_mean"].astype(np.float32),
        "cond_std": d["cond_std"].astype(np.float32),
        "history_window": int(d["history_window"][0]) if "history_window" in d else 1,
        "raw_obs_dim": int(d["raw_obs_dim"][0]) if "raw_obs_dim" in d else 6,
    }


def normalize_obs(x, norm):
    return (x - norm["obs_mean"]) / norm["obs_std"]


def normalize_cond(x, norm):
    return (x - norm["cond_mean"]) / norm["cond_std"]


def denormalize_act(x, norm):
    return x * norm["act_std"] + norm["act_mean"]


def build_model(obs_dim, act_dim, cond_dim, horizon, model_dim, dim_mult, diffusion_steps, ema_rate, device, predict_noise):
    traj_dim = obs_dim + act_dim + cond_dim

    nn_diffusion = JannerUNet1d(
        in_dim=traj_dim,
        model_dim=model_dim,
        emb_dim=model_dim,
        dim_mult=dim_mult,
        timestep_emb_type="positional",
        attention=False,
        kernel_size=5,
    ).to(device)

    fix_mask = torch.zeros((horizon, traj_dim), device=device)
    fix_mask[0, :obs_dim] = 1.0
    fix_mask[:, obs_dim + act_dim:] = 1.0

    loss_weight = torch.ones((horizon, traj_dim), device=device)
    loss_weight[:, obs_dim + act_dim:] = 0.0

    return DiscreteDiffusionSDE(
        nn_diffusion=nn_diffusion,
        nn_condition=None,
        fix_mask=fix_mask,
        loss_weight=loss_weight,
        classifier=None,
        ema_rate=ema_rate,
        device=device,
        diffusion_steps=diffusion_steps,
        predict_noise=predict_noise,
    )


def sample_action_chunk(
    agent,
    obs_hist_raw,
    cond_raw,
    normalizer,
    horizon,
    obs_dim,
    act_dim,
    cond_dim,
    device,
    sample_steps,
    use_ema,
    num_samples,
    temperature,
):
    traj_dim = obs_dim + act_dim + cond_dim

    obs_norm = normalize_obs(obs_hist_raw[None, :], normalizer)[0]
    cond_norm = normalize_cond(cond_raw[None, :], normalizer)[0]

    prior = np.zeros((num_samples, horizon, traj_dim), dtype=np.float32)
    prior[:, 0, :obs_dim] = obs_norm[None, :]
    prior[:, :, obs_dim + act_dim:] = cond_norm[None, None, :]
    prior_t = torch.tensor(prior, device=device)

    out = agent.sample(
        prior=prior_t,
        n_samples=num_samples,
        sample_steps=sample_steps,
        solver="ddpm",
        use_ema=use_ema,
        temperature=temperature,
        preserve_history=False,
    )

    sampled = out[0] if isinstance(out, tuple) else out
    act_norm_chunk = sampled[:, :, obs_dim : obs_dim + act_dim].mean(dim=0).detach().cpu().numpy().astype(np.float32)
    return denormalize_act(act_norm_chunk, normalizer)


def plan_offline_trajectory(agent, args, normalizer, start_xyz, goal_xyz, obstacle_xyz, obstacle_radius, obs_dim, cond_dim):
    history_window = int(normalizer["history_window"])
    curr = start_xyz.copy()

    obs0 = np.concatenate([goal_xyz - curr, obstacle_xyz - curr], axis=0).astype(np.float32)
    history = [obs0.copy() for _ in range(history_window)]
    cond = np.zeros((cond_dim,), dtype=np.float32)

    traj = [curr.copy()]
    reached = False

    step = 0
    while step < int(args.plan_steps):
        if np.linalg.norm(curr - goal_xyz) <= args.goal_tol:
            reached = True
            break

        obs_hist_raw = np.concatenate(history, axis=0).astype(np.float32)
        act_chunk = sample_action_chunk(
            agent=agent,
            obs_hist_raw=obs_hist_raw,
            cond_raw=cond,
            normalizer=normalizer,
            horizon=args.horizon,
            obs_dim=obs_dim,
            act_dim=3,
            cond_dim=cond_dim,
            device=args.device,
            sample_steps=args.sample_steps,
            use_ema=args.use_ema,
            num_samples=args.num_action_samples,
            temperature=args.temperature,
        )

        chunk = min(int(args.action_chunk_size), int(args.horizon), int(args.plan_steps) - step)
        for k in range(chunk):
            if np.linalg.norm(curr - goal_xyz) <= args.goal_tol:
                reached = True
                break

            act = act_chunk[k].astype(np.float32)
            if args.max_action_norm > 0:
                n = float(np.linalg.norm(act))
                if n > args.max_action_norm:
                    act = act * (args.max_action_norm / (n + 1e-8))

            curr = curr + act
            traj.append(curr.copy())

            next_obs = np.concatenate([goal_xyz - curr, obstacle_xyz - curr], axis=0).astype(np.float32)
            history = [next_obs] + history[:-1]
            step += 1

        if reached:
            break

    traj = np.asarray(traj, dtype=np.float32)
    min_dist = float(np.min(np.linalg.norm(traj - obstacle_xyz[None, :], axis=1) - obstacle_radius))
    final_err = float(np.linalg.norm(traj[-1] - goal_xyz))

    return traj, reached, min_dist, final_err


def execute_planned_trajectory(target_pub, obstacle_pub, plan_xyz, start_xyz, goal_xyz, obstacle_xyz, obstacle_radius, control_hz, waypoint_repeats, plotter=None):
    rate = rospy.Rate(float(control_hz))
    for i in range(len(plan_xyz)):
        target = plan_xyz[i]
        for _ in range(int(waypoint_repeats)):
            if rospy.is_shutdown():
                return
            publish_obstacle(obstacle_pub, obstacle_xyz, obstacle_radius)
            publish_target(target_pub, target)
            if ee_msg is not None and plotter is not None:
                curr = parse_ee_position(ee_msg)
                plotter.update(curr, start_xyz, goal_xyz, obstacle_xyz, obstacle_radius, target_xyz=target)
            rate.sleep()


def main():
    parser = argparse.ArgumentParser(description="Debug: read start state, offline plan full trajectory, then execute on Gen3 sim")

    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--normalizer", type=str, default="")
    parser.add_argument("--train_config", type=str, default="")

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--model_dim", type=int, default=64)
    parser.add_argument("--dim_mult", type=int, nargs="+", default=[1, 2, 2])
    parser.add_argument("--diffusion_steps", type=int, default=20)
    parser.add_argument("--ema_rate", type=float, default=0.995)
    parser.add_argument("--predict_noise", action="store_true")

    parser.add_argument("--sample_steps", type=int, default=10)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--num_action_samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_action_norm", type=float, default=0.05)
    parser.add_argument("--action_chunk_size", type=int, default=4)

    parser.add_argument("--goal_x", type=float, required=True)
    parser.add_argument("--goal_y", type=float, required=True)
    parser.add_argument("--goal_z", type=float, required=True)
    parser.add_argument("--start_x", type=float, default=None)
    parser.add_argument("--start_y", type=float, default=None)
    parser.add_argument("--start_z", type=float, default=None)

    parser.add_argument("--obstacle_x", type=float, required=True)
    parser.add_argument("--obstacle_y", type=float, required=True)
    parser.add_argument("--obstacle_z", type=float, required=True)
    parser.add_argument("--obstacle_radius", type=float, default=0.06)
    parser.add_argument("--obstacle_topic", type=str, default=OBSTACLE_TOPIC)
    parser.add_argument("--obstacle_warmup_steps", type=int, default=40)
    parser.add_argument("--far_obstacle_x", type=float, default=10.0)
    parser.add_argument("--far_obstacle_y", type=float, default=10.0)
    parser.add_argument("--far_obstacle_z", type=float, default=10.0)
    parser.add_argument("--far_obstacle_radius", type=float, default=0.01)

    parser.add_argument("--wait_for_ee_timeout", type=float, default=10.0)
    parser.add_argument("--start_avg_steps", type=int, default=15)
    parser.add_argument("--start_avg_hz", type=float, default=30.0)
    parser.add_argument("--start_reach_tol", type=float, default=0.01)
    parser.add_argument("--start_stable_steps", type=int, default=15)
    parser.add_argument("--start_reach_timeout", type=float, default=20.0)

    parser.add_argument("--plan_steps", type=int, default=500)
    parser.add_argument("--goal_tol", type=float, default=0.01)

    parser.add_argument("--control_hz", type=float, default=20.0)
    parser.add_argument("--waypoint_repeats", type=int, default=2)
    parser.add_argument("--save_plan_path", type=str, default="")
    parser.add_argument("--live_plot", action="store_true")
    parser.add_argument("--live_plot_trail_len", type=int, default=800)

    args = parser.parse_args()
    if args.action_chunk_size < 1:
        raise ValueError("--action_chunk_size must be >= 1")

    set_seed(args.seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, fallback to CPU.")
        args.device = "cpu"

    ckpt_dir = os.path.dirname(args.ckpt)
    if args.normalizer == "":
        args.normalizer = os.path.join(ckpt_dir, "normalizer.npz")
    if args.train_config == "":
        args.train_config = os.path.join(ckpt_dir, "train_config.json")

    if os.path.exists(args.train_config):
        with open(args.train_config, "r") as f:
            cfg = json.load(f)
        args.horizon = int(cfg.get("horizon", args.horizon))
        args.model_dim = int(cfg.get("model_dim", args.model_dim))
        args.diffusion_steps = int(cfg.get("diffusion_steps", args.diffusion_steps))
        args.ema_rate = float(cfg.get("ema_rate", args.ema_rate))
        args.predict_noise = bool(cfg.get("predict_noise", args.predict_noise))
        if "dim_mult" in cfg and isinstance(cfg["dim_mult"], list) and len(cfg["dim_mult"]) > 0:
            args.dim_mult = [int(v) for v in cfg["dim_mult"]]

    normalizer = load_normalizer(args.normalizer)
    history_window = int(normalizer["history_window"])
    raw_obs_dim = int(normalizer.get("raw_obs_dim", 6))
    obs_dim = history_window * raw_obs_dim
    cond_dim = int(normalizer["cond_mean"].shape[0])

    agent = build_model(
        obs_dim=obs_dim,
        act_dim=3,
        cond_dim=cond_dim,
        horizon=args.horizon,
        model_dim=args.model_dim,
        dim_mult=args.dim_mult,
        diffusion_steps=args.diffusion_steps,
        ema_rate=args.ema_rate,
        device=args.device,
        predict_noise=args.predict_noise,
    )
    agent.load(args.ckpt)
    agent.eval()

    goal_xyz = np.array([args.goal_x, args.goal_y, args.goal_z], dtype=np.float32)
    obstacle_xyz = np.array([args.obstacle_x, args.obstacle_y, args.obstacle_z], dtype=np.float32)
    far_obstacle_xyz = np.array([args.far_obstacle_x, args.far_obstacle_y, args.far_obstacle_z], dtype=np.float32)

    plotter = None
    if args.live_plot:
        try:
            plotter = Live3DPlot(trail_len=args.live_plot_trail_len)
        except Exception as e:
            print(f"[warn] failed to initialize live 3D plot: {e}")

    rospy.init_node("debug_offline_rollout_then_execute", anonymous=True)
    rospy.Subscriber(EE_TOPIC, Float64MultiArray, ee_cb, queue_size=1)
    target_pub = rospy.Publisher(TARGET_TOPIC, Float64MultiArray, queue_size=1)
    obstacle_pub = rospy.Publisher(args.obstacle_topic, Float64MultiArray, queue_size=1, latch=True)

    if not wait_for_first_ee(args.wait_for_ee_timeout):
        raise RuntimeError("Timed out waiting for /gen3_2f/robot_ee_pose")

    # Publish obstacle first so debug planning/execution sees the intended scene in sim.
    warmup_rate = rospy.Rate(max(1.0, float(args.start_avg_hz)))
    for _ in range(int(args.obstacle_warmup_steps)):
        if rospy.is_shutdown():
            break
        publish_obstacle(obstacle_pub, far_obstacle_xyz, args.far_obstacle_radius)
        warmup_rate.sleep()

    if args.start_x is not None and args.start_y is not None and args.start_z is not None:
        start_target_xyz = np.array([args.start_x, args.start_y, args.start_z], dtype=np.float32)
        print(f"move_to_start_target: {start_target_xyz.tolist()}")
    else:
        start_target_xyz = parse_ee_position(ee_msg)
        print("move_to_start_target not provided; using current EE pose")

    reached_start = move_to_start_and_wait(
        target_pub=target_pub,
        obstacle_pub=obstacle_pub,
        start_xyz=start_target_xyz,
        obstacle_xyz=far_obstacle_xyz,
        obstacle_radius=args.far_obstacle_radius,
        rate_hz=args.control_hz,
        tol=args.start_reach_tol,
        stable_steps=args.start_stable_steps,
        timeout=args.start_reach_timeout,
    )
    if not reached_start:
        print("[warn] did not fully settle at start target before planning")

    # Restore real obstacle before planning/execution phase.
    for _ in range(int(args.obstacle_warmup_steps)):
        if rospy.is_shutdown():
            break
        publish_obstacle(obstacle_pub, obstacle_xyz, args.obstacle_radius)
        warmup_rate.sleep()

    start_xyz = read_start_state(args.start_avg_steps, args.start_avg_hz)
    print("===== Start State =====")
    print(f"start_xyz: {start_xyz.tolist()}")
    print(f"goal_xyz: {goal_xyz.tolist()}")
    print(f"obstacle_xyz: {obstacle_xyz.tolist()} radius={float(args.obstacle_radius):.4f}")

    if plotter is not None:
        # Only visualize trajectory after robot has reached start.
        plotter.reset_trail()

    t_plan_start = time.perf_counter()
    plan_xyz, reached_in_plan, min_dist, final_err = plan_offline_trajectory(
        agent=agent,
        args=args,
        normalizer=normalizer,
        start_xyz=start_xyz,
        goal_xyz=goal_xyz,
        obstacle_xyz=obstacle_xyz,
        obstacle_radius=args.obstacle_radius,
        obs_dim=obs_dim,
        cond_dim=cond_dim,
    )
    plan_dt = time.perf_counter() - t_plan_start

    print("===== Offline Plan Summary =====")
    print(f"planned_waypoints: {len(plan_xyz)}")
    print(f"reached_goal_in_plan: {bool(reached_in_plan)}")
    print(f"planned_final_goal_error: {float(final_err):.6f}")
    print(f"planned_min_distance_to_obstacle_surface: {float(min_dist):.6f}")
    print(f"diffusion_planning_time_sec: {float(plan_dt):.6f}")

    if args.save_plan_path != "":
        save_dir = os.path.dirname(args.save_plan_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        np.savez(
            args.save_plan_path,
            start_xyz=start_xyz,
            goal_xyz=goal_xyz,
            obstacle_xyz=obstacle_xyz,
            obstacle_radius=np.array([args.obstacle_radius], dtype=np.float32),
            planned_trajectory=plan_xyz,
            reached_goal_in_plan=np.array([1 if reached_in_plan else 0], dtype=np.int64),
            planned_final_goal_error=np.array([final_err], dtype=np.float32),
            planned_min_dist=np.array([min_dist], dtype=np.float32),
        )
        print(f"saved_plan: {args.save_plan_path}")

    print("===== Execute Planned Trajectory =====")
    execute_planned_trajectory(
        target_pub=target_pub,
        obstacle_pub=obstacle_pub,
        plan_xyz=plan_xyz,
        start_xyz=start_xyz,
        goal_xyz=goal_xyz,
        obstacle_xyz=obstacle_xyz,
        obstacle_radius=args.obstacle_radius,
        control_hz=args.control_hz,
        waypoint_repeats=args.waypoint_repeats,
        plotter=plotter,
    )

    print("execution_done")

    if plotter is not None:
        try:
            plotter.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
