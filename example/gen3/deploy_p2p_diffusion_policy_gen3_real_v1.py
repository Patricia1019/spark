#!/usr/bin/env python3
import argparse
import json
import os
import threading
import time
from collections import deque

import numpy as np
import rospy
import torch
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped

from cleandiffuser.diffusion import DiscreteDiffusionSDE
from cleandiffuser.nn_diffusion import JannerUNet1d


EE_TOPIC = "/kinova_ros_control/feedback_cartesian_fk"
TARGET_TOPIC = "/kinova_ros_control/cartesian_target"
OBSTACLE_TOPIC = "/gen3_2f/human_state"

ee_msg = None


def resolve_video_path(video_path):
    if video_path == "":
        os.makedirs("logs", exist_ok=True)
        return os.path.join("logs", f"p2p_real_viz_{time.strftime('%Y%m%d_%H%M%S')}.mp4")

    if video_path.endswith(os.sep) or os.path.isdir(video_path):
        os.makedirs(video_path, exist_ok=True)
        return os.path.join(video_path, f"p2p_real_viz_{time.strftime('%Y%m%d_%H%M%S')}.mp4")

    root, ext = os.path.splitext(video_path)
    if ext == "":
        video_path = root + ".mp4"

    video_dir = os.path.dirname(video_path)
    if video_dir != "":
        os.makedirs(video_dir, exist_ok=True)
    return video_path


class Live3DPlot:
    def __init__(self, trail_len=600, video_path=None, video_fps=20.0, video_stride=5, video_max_frames=2000):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.trail_len = int(trail_len)
        self.trail = []
        self.video_path = video_path
        self.video_fps = float(video_fps)
        self.video_stride = max(int(video_stride), 1)
        self.video_max_frames = max(int(video_max_frames), 1)
        self.video_frames = []
        self.update_count = 0

        self.plt.ion()
        self.fig = self.plt.figure(figsize=(8, 6))
        self.ax = self.fig.add_subplot(111, projection="3d")
        self.ax.set_title("Gen3 Diffusion Policy Deployment (3D)")
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.set_zlabel("Z (m)")

        (self.ee_line,) = self.ax.plot([], [], [], color="tab:blue", linewidth=1.8, label="EE trail")
        (self.ee_point,) = self.ax.plot([], [], [], "o", color="tab:blue", markersize=6, label="EE")
        (self.target_point,) = self.ax.plot([], [], [], "o", color="tab:cyan", markersize=6, label="Target")
        (self.goal_point,) = self.ax.plot([], [], [], "o", color="tab:green", markersize=7, label="Goal")
        (self.obstacle_point,) = self.ax.plot([], [], [], "o", color="tab:red", markersize=7, label="Obstacle")

        self.ax.legend(loc="upper left")
        self._sphere_surface = None

        self.fig.tight_layout()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def _capture_video_frame(self):
        if self.video_path is None:
            return
        if len(self.video_frames) >= self.video_max_frames:
            return
        self.fig.canvas.draw()
        width, height = self.fig.canvas.get_width_height()
        rgba = np.frombuffer(self.fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(height, width, 4)
        self.video_frames.append(rgba[:, :, :3].copy())

    def _set_axis_limits(self, ee_xyz, target_xyz, goal_xyz, obstacle_xyz, obstacle_radius):
        pts = np.vstack([ee_xyz[None, :], target_xyz[None, :], goal_xyz[None, :], obstacle_xyz[None, :]])
        mins = pts.min(axis=0)
        maxs = pts.max(axis=0)
        mins = mins - (0.08 + float(obstacle_radius))
        maxs = maxs + (0.08 + float(obstacle_radius))

        span = np.maximum(maxs - mins, 0.12)
        center = 0.5 * (mins + maxs)
        half = 0.55 * np.max(span)

        self.ax.set_xlim(center[0] - half, center[0] + half)
        self.ax.set_ylim(center[1] - half, center[1] + half)
        self.ax.set_zlim(center[2] - half, center[2] + half)

    def _draw_sphere(self, center_xyz, radius):
        if self._sphere_surface is not None:
            self._sphere_surface.remove()

        u = np.linspace(0.0, 2.0 * np.pi, 24)
        v = np.linspace(0.0, np.pi, 16)
        x = float(center_xyz[0]) + float(radius) * np.outer(np.cos(u), np.sin(v))
        y = float(center_xyz[1]) + float(radius) * np.outer(np.sin(u), np.sin(v))
        z = float(center_xyz[2]) + float(radius) * np.outer(np.ones_like(u), np.cos(v))
        self._sphere_surface = self.ax.plot_surface(x, y, z, color="tab:red", alpha=0.18, linewidth=0.0)

    def update(self, ee_xyz, target_xyz, goal_xyz, obstacle_xyz, obstacle_radius):
        self.trail.append(np.asarray(ee_xyz, dtype=np.float32))
        if len(self.trail) > self.trail_len:
            self.trail = self.trail[-self.trail_len :]

        trail_np = np.asarray(self.trail, dtype=np.float32)
        self.ee_line.set_data(trail_np[:, 0], trail_np[:, 1])
        self.ee_line.set_3d_properties(trail_np[:, 2])

        self.ee_point.set_data([float(ee_xyz[0])], [float(ee_xyz[1])])
        self.ee_point.set_3d_properties([float(ee_xyz[2])])

        self.target_point.set_data([float(target_xyz[0])], [float(target_xyz[1])])
        self.target_point.set_3d_properties([float(target_xyz[2])])

        self.goal_point.set_data([float(goal_xyz[0])], [float(goal_xyz[1])])
        self.goal_point.set_3d_properties([float(goal_xyz[2])])

        self.obstacle_point.set_data([float(obstacle_xyz[0])], [float(obstacle_xyz[1])])
        self.obstacle_point.set_3d_properties([float(obstacle_xyz[2])])

        self._draw_sphere(obstacle_xyz, obstacle_radius)
        self._set_axis_limits(ee_xyz, target_xyz, goal_xyz, obstacle_xyz, obstacle_radius)

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

        self.update_count += 1
        if self.update_count % self.video_stride == 0:
            self._capture_video_frame()

    def save_video(self):
        if self.video_path is None or len(self.video_frames) == 0:
            return
        try:
            import cv2

            first_frame = np.asarray(self.video_frames[0], dtype=np.uint8)
            height, width = first_frame.shape[:2]
            writer = cv2.VideoWriter(
                self.video_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.video_fps,
                (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError("OpenCV VideoWriter failed to open MP4 output")
            for frame in self.video_frames:
                frame_rgb = np.asarray(frame, dtype=np.uint8)
                if frame_rgb.shape[:2] != (height, width):
                    frame_rgb = cv2.resize(frame_rgb, (width, height), interpolation=cv2.INTER_AREA)
                writer.write(cv2.cvtColor(np.ascontiguousarray(frame_rgb), cv2.COLOR_RGB2BGR))
            writer.release()
            print(f"Saved visualization video: {self.video_path} ({len(self.video_frames)} frames @ {self.video_fps:.1f} fps)")
        except Exception as exc:
            print(f"Failed to save visualization video to {self.video_path}: {exc}")

    def close(self):
        self.save_video()
        self.plt.ioff()
        self.plt.close(self.fig)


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
    # Real Kinova feedback is geometry_msgs/PoseStamped from
    # /kinova_ros_control/feedback_cartesian_fk.
    return np.array(
        [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
        dtype=np.float32,
    )


def quat_norm(qx: float, qy: float, qz: float, qw: float):
    n = float(np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw))
    if n < 1e-12:
        raise ValueError("Quaternion norm is zero.")
    return qx / n, qy / n, qz / n, qw / n


def publish_target(pub, target_xyz):
    # Real Kinova Cartesian target is geometry_msgs/PoseStamped on
    # /kinova_ros_control/cartesian_target. Orientation is held fixed.
    msg = PoseStamped()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = publish_target.frame_id
    msg.pose.position.x = float(target_xyz[0])
    msg.pose.position.y = float(target_xyz[1])
    msg.pose.position.z = float(target_xyz[2])
    msg.pose.orientation.x = publish_target.qx
    msg.pose.orientation.y = publish_target.qy
    msg.pose.orientation.z = publish_target.qz
    msg.pose.orientation.w = publish_target.qw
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
    # Average across sample dimension, keep temporal chunk [H, act_dim].
    act_norm_chunk = sampled[:, :, obs_dim : obs_dim + act_dim].mean(dim=0).detach().cpu().numpy().astype(np.float32)
    return denormalize_act(act_norm_chunk, normalizer)


def wait_for_first_ee(timeout_s):
    start = rospy.Time.now().to_sec()
    while not rospy.is_shutdown():
        if ee_msg is not None:
            return True
        if rospy.Time.now().to_sec() - start > timeout_s:
            return False
        rospy.sleep(0.02)
    return False


def move_to_start_and_wait(target_pub, obstacle_pub, start_xyz, obstacle_xyz, obstacle_radius, rate, args):
    stable_count = 0
    start_t = rospy.Time.now().to_sec()
    while not rospy.is_shutdown():
        publish_obstacle(obstacle_pub, obstacle_xyz, obstacle_radius)
        publish_target(target_pub, start_xyz)

        if ee_msg is not None:
            curr = parse_ee_position(ee_msg)
            if args.live_plot and args.live_plotter is not None:
                args.live_plotter.update(curr, start_xyz, args.goal_xyz, obstacle_xyz, obstacle_radius)
            pos_err = float(np.linalg.norm(curr - start_xyz))
            if pos_err <= args.start_reach_tol:
                stable_count += 1
            else:
                stable_count = 0

            if stable_count >= int(args.start_stable_steps):
                return True

        if rospy.Time.now().to_sec() - start_t > float(args.start_reach_timeout):
            return False

        rate.sleep()

    return False


def wait_until_step_reached(target_pub, obstacle_pub, target_xyz, obstacle_xyz, obstacle_radius, rate, args):
    stable_count = 0
    start_t = rospy.Time.now().to_sec()
    curr = None

    while not rospy.is_shutdown():
        publish_obstacle(obstacle_pub, obstacle_xyz, obstacle_radius)
        publish_target(target_pub, target_xyz)

        if ee_msg is not None:
            curr = parse_ee_position(ee_msg)
            if args.live_plot and args.live_plotter is not None:
                args.live_plotter.update(curr, target_xyz, args.goal_xyz, obstacle_xyz, obstacle_radius)

            pos_err = float(np.linalg.norm(curr - target_xyz))
            if pos_err <= float(args.step_reach_tol):
                stable_count += 1
            else:
                stable_count = 0

            if stable_count >= int(args.step_stable_steps):
                return curr, True

        if rospy.Time.now().to_sec() - start_t > float(args.step_reach_timeout):
            return curr, False

        rate.sleep()

    return curr, False


def main():
    parser = argparse.ArgumentParser(description="Deploy trained p2p diffusion policy on real Kinova Gen3.")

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
    parser.add_argument("--chunk_prefetch_steps", type=int, default=1)
    parser.add_argument("--rtc_prefix_blend", action="store_true")
    parser.add_argument("--rtc_execution_horizon", type=int, default=10)
    parser.add_argument("--step_settle_mode", action="store_true")
    parser.add_argument("--step_reach_tol", type=float, default=0.008)
    parser.add_argument("--step_stable_steps", type=int, default=2)
    parser.add_argument("--step_reach_timeout", type=float, default=2.0)

    parser.add_argument("--goal_x", type=float, required=True)
    parser.add_argument("--goal_y", type=float, required=True)
    parser.add_argument("--goal_z", type=float, required=True)

    # Point A of the trajectory. If not provided, falls back to current EE pose.
    parser.add_argument("--start_x", type=float, default=None)
    parser.add_argument("--start_y", type=float, default=None)
    parser.add_argument("--start_z", type=float, default=None)

    parser.add_argument("--obstacle_x", type=float, required=True)
    parser.add_argument("--obstacle_y", type=float, required=True)
    parser.add_argument("--obstacle_z", type=float, required=True)
    parser.add_argument("--obstacle_radius", type=float, default=0.06)

    parser.add_argument("--target_topic", type=str, default=TARGET_TOPIC)
    parser.add_argument("--feedback_topic", type=str, default=EE_TOPIC)
    parser.add_argument("--frame_id", type=str, default="base_link")
    parser.add_argument("--qx", type=float, default=0.70710678, help="Command orientation quaternion x")
    parser.add_argument("--qy", type=float, default=0.70710678, help="Command orientation quaternion y")
    parser.add_argument("--qz", type=float, default=0.0, help="Command orientation quaternion z")
    parser.add_argument("--qw", type=float, default=0.0, help="Command orientation quaternion w")
    parser.add_argument("--obstacle_topic", type=str, default=OBSTACLE_TOPIC)
    parser.add_argument("--obstacle_warmup_steps", type=int, default=40)
    parser.add_argument("--use_far_obstacle_while_return_start", action="store_true")
    parser.add_argument("--disable_far_obstacle_while_return_start", action="store_false", dest="use_far_obstacle_while_return_start")
    parser.add_argument("--far_obstacle_x", type=float, default=10.0)
    parser.add_argument("--far_obstacle_y", type=float, default=10.0)
    parser.add_argument("--far_obstacle_z", type=float, default=10.0)
    parser.add_argument("--far_obstacle_radius", type=float, default=0.01)

    parser.add_argument("--control_hz", type=float, default=20.0)
    parser.add_argument("--max_steps", type=int, default=500)
    parser.add_argument("--goal_tol", type=float, default=0.01)
    parser.add_argument("--wait_for_ee_timeout", type=float, default=10.0)
    parser.add_argument("--publish_hold_steps", type=int, default=25)
    parser.add_argument("--start_reach_tol", type=float, default=0.01)
    parser.add_argument("--start_stable_steps", type=int, default=15)
    parser.add_argument("--start_reach_timeout", type=float, default=20.0)
    parser.add_argument("--live_plot", action="store_true")
    parser.add_argument("--live_plot_trail_len", type=int, default=600)
    parser.add_argument("--save_video", action="store_true", help="Save the live 3D visualization as an MP4 when the script exits.")
    parser.add_argument("--video_path", type=str, default="", help="Output MP4 path. Defaults to logs/p2p_real_viz_<timestamp>.mp4")
    parser.add_argument("--video_fps", type=float, default=20.0)
    parser.add_argument("--video_stride", type=int, default=5, help="Record every N live-plot updates to limit memory and file size.")
    parser.add_argument("--video_max_frames", type=int, default=2000)
    parser.set_defaults(use_far_obstacle_while_return_start=True)

    args = parser.parse_args()
    if args.action_chunk_size < 1:
        raise ValueError("--action_chunk_size must be >= 1")
    if args.chunk_prefetch_steps < 0:
        raise ValueError("--chunk_prefetch_steps must be >= 0")
    if args.rtc_execution_horizon < 1:
        raise ValueError("--rtc_execution_horizon must be >= 1")

    publish_target.qx, publish_target.qy, publish_target.qz, publish_target.qw = quat_norm(
        args.qx, args.qy, args.qz, args.qw
    )
    publish_target.frame_id = args.frame_id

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
    act_dim = 3
    cond_dim = int(normalizer["cond_mean"].shape[0])

    agent = build_model(
        obs_dim=obs_dim,
        act_dim=act_dim,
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
    args.goal_xyz = goal_xyz

    rospy.init_node("deploy_p2p_diffusion_policy_gen3", anonymous=True)
    rospy.Subscriber(args.feedback_topic, PoseStamped, ee_cb, queue_size=1)
    target_pub = rospy.Publisher(args.target_topic, PoseStamped, queue_size=1)
    # Use a latched obstacle publisher so latest obstacle location is retained for late subscribers.
    obstacle_pub = rospy.Publisher(args.obstacle_topic, Float64MultiArray, queue_size=1, latch=True)

    rospy.loginfo(
        "Obstacle publish config: topic=%s xyz=(%.3f, %.3f, %.3f) radius=%.3f",
        args.obstacle_topic,
        float(obstacle_xyz[0]),
        float(obstacle_xyz[1]),
        float(obstacle_xyz[2]),
        float(args.obstacle_radius),
    )

    rospy.loginfo(
        "Real robot ROS topics: target=%s feedback=%s frame_id=%s q=(%.4f, %.4f, %.4f, %.4f)",
        args.target_topic,
        args.feedback_topic,
        args.frame_id,
        publish_target.qx,
        publish_target.qy,
        publish_target.qz,
        publish_target.qw,
    )

    args.live_plotter = None
    if args.live_plot:
        try:
            video_path = None
            if args.save_video:
                video_path = resolve_video_path(args.video_path)
            args.live_plotter = Live3DPlot(
                trail_len=args.live_plot_trail_len,
                video_path=video_path,
                video_fps=args.video_fps,
                video_stride=args.video_stride,
                video_max_frames=args.video_max_frames,
            )
            rospy.loginfo("Live 3D visualization enabled")
            if video_path is not None:
                rospy.loginfo("Visualization video recording enabled: %s", video_path)
        except Exception as e:
            rospy.logwarn(f"Failed to initialize live 3D plot: {e}")
            args.live_plot = False

    if not wait_for_first_ee(args.wait_for_ee_timeout):
        raise RuntimeError("Timed out waiting for real Kinova Cartesian feedback topic")

    curr = parse_ee_position(ee_msg)
    if args.start_x is not None and args.start_y is not None and args.start_z is not None:
        start_xyz = np.array([args.start_x, args.start_y, args.start_z], dtype=np.float32)
        rospy.loginfo(
            "Using provided Point A as start: (%.3f, %.3f, %.3f)",
            float(start_xyz[0]),
            float(start_xyz[1]),
            float(start_xyz[2]),
        )
    else:
        start_xyz = curr.copy()
        rospy.logwarn(
            "Point A (--start_x/y/z) not provided; falling back to current EE pose as start: (%.3f, %.3f, %.3f)",
            float(start_xyz[0]),
            float(start_xyz[1]),
            float(start_xyz[2]),
        )
    obs0 = np.concatenate([goal_xyz - curr, obstacle_xyz - curr], axis=0).astype(np.float32)
    history = [obs0.copy() for _ in range(history_window)]

    cond = np.zeros((cond_dim,), dtype=np.float32)
    rate = rospy.Rate(float(args.control_hz))
    reached = False
    exec_traj = [curr.copy()]

    # Timing stats for runtime diagnostics.
    target_dt = 1.0 / max(float(args.control_hz), 1e-6)
    loop_dt_samples = []
    infer_dt_samples = []
    settle_dt_samples = []

    # Always move to start first, independent of runtime mode.
    start_phase_obstacle_xyz = obstacle_xyz
    start_phase_obstacle_radius = args.obstacle_radius
    if args.use_far_obstacle_while_return_start:
        start_phase_obstacle_xyz = far_obstacle_xyz
        start_phase_obstacle_radius = args.far_obstacle_radius
        rospy.loginfo(
            "Using far obstacle during return-to-start: xyz=(%.2f, %.2f, %.2f), radius=%.3f",
            float(start_phase_obstacle_xyz[0]),
            float(start_phase_obstacle_xyz[1]),
            float(start_phase_obstacle_xyz[2]),
            float(start_phase_obstacle_radius),
        )

    for _ in range(int(args.obstacle_warmup_steps)):
        if rospy.is_shutdown():
            break
        publish_obstacle(obstacle_pub, start_phase_obstacle_xyz, start_phase_obstacle_radius)
        rate.sleep()

    rospy.loginfo(
        "Return-to-start before inference: start=(%.3f, %.3f, %.3f), tol=%.4f",
        float(start_xyz[0]),
        float(start_xyz[1]),
        float(start_xyz[2]),
        float(args.start_reach_tol),
    )
    reached_start = move_to_start_and_wait(
        target_pub=target_pub,
        obstacle_pub=obstacle_pub,
        start_xyz=start_xyz,
        obstacle_xyz=start_phase_obstacle_xyz,
        obstacle_radius=start_phase_obstacle_radius,
        rate=rate,
        args=args,
    )
    if not reached_start:
        rospy.logwarn("Failed to settle at start position before inference; proceeding anyway.")

    if ee_msg is not None:
        curr = parse_ee_position(ee_msg)

    # Restore real obstacle before inference.
    for _ in range(int(args.obstacle_warmup_steps)):
        if rospy.is_shutdown():
            break
        publish_obstacle(obstacle_pub, obstacle_xyz, args.obstacle_radius)
        rate.sleep()

    obs0 = np.concatenate([goal_xyz - curr, obstacle_xyz - curr], axis=0).astype(np.float32)
    history = [obs0.copy() for _ in range(history_window)]

    if args.step_settle_mode:
        rospy.loginfo("Running in step-settle mode: infer 1 step -> move -> re-infer")
        step = 0
        prev_loop_t = time.perf_counter()
        while step < int(args.max_steps) and not rospy.is_shutdown():
            now_t = time.perf_counter()
            loop_dt_samples.append(now_t - prev_loop_t)
            prev_loop_t = now_t

            publish_obstacle(obstacle_pub, obstacle_xyz, args.obstacle_radius)

            if ee_msg is not None:
                curr = parse_ee_position(ee_msg)

            curr_obs = np.concatenate([goal_xyz - curr, obstacle_xyz - curr], axis=0).astype(np.float32)
            history = [curr_obs] + history[:-1]

            if np.linalg.norm(curr - goal_xyz) <= args.goal_tol:
                reached = True
                break

            obs_hist_raw = np.concatenate(history, axis=0).astype(np.float32)
            inf_t0 = time.perf_counter()
            act_chunk = sample_action_chunk(
                agent=agent,
                obs_hist_raw=obs_hist_raw,
                cond_raw=cond,
                normalizer=normalizer,
                horizon=args.horizon,
                obs_dim=obs_dim,
                act_dim=act_dim,
                cond_dim=cond_dim,
                device=args.device,
                sample_steps=args.sample_steps,
                use_ema=args.use_ema,
                num_samples=args.num_action_samples,
                temperature=args.temperature,
            )
            infer_dt_samples.append(time.perf_counter() - inf_t0)

            act = act_chunk[0].astype(np.float32)
            if args.max_action_norm > 0:
                n = float(np.linalg.norm(act))
                if n > args.max_action_norm:
                    act = act * (args.max_action_norm / (n + 1e-8))

            target_xyz = curr + act
            settle_t0 = time.perf_counter()
            curr_after, settled = wait_until_step_reached(
                target_pub=target_pub,
                obstacle_pub=obstacle_pub,
                target_xyz=target_xyz,
                obstacle_xyz=obstacle_xyz,
                obstacle_radius=args.obstacle_radius,
                rate=rate,
                args=args,
            )
            settle_dt_samples.append(time.perf_counter() - settle_t0)
            if curr_after is not None:
                curr = curr_after

            exec_traj.append(curr.copy())
            step += 1

            if not settled:
                rospy.logwarn_throttle(1.0, "Step settle timeout; continuing with latest measured state")

            rospy.loginfo_throttle(
                1.0,
                f"step={step} goal_err={np.linalg.norm(curr - goal_xyz):.4f} "
                f"obs_dist={(np.linalg.norm(curr - obstacle_xyz) - args.obstacle_radius):.4f}",
            )

    else:

        infer_state = {"running": False, "ready": False, "chunk": None, "error": None, "infer_dt": None}
        infer_lock = threading.Lock()
        action_queue = deque()
        current_chunk_actions = None
        executed_from_current_chunk = 0

        def blend_with_prefix(new_chunk, prev_leftover, inference_delay):
            if prev_leftover is None or len(prev_leftover) == 0:
                return new_chunk
            blended = new_chunk.copy()
            h = int(args.rtc_execution_horizon)
            n = min(len(blended), len(prev_leftover), h)
            for t in range(n):
                w = max(0.0, 1.0 - float(inference_delay + t) / float(h))
                blended[t] = w * prev_leftover[t] + (1.0 - w) * blended[t]
            return blended

        def inference_worker(obs_hist_raw_snapshot, prev_leftover, inference_delay):
            try:
                t0 = time.perf_counter()
                chunk_all = sample_action_chunk(
                    agent=agent,
                    obs_hist_raw=obs_hist_raw_snapshot,
                    cond_raw=cond,
                    normalizer=normalizer,
                    horizon=args.horizon,
                    obs_dim=obs_dim,
                    act_dim=act_dim,
                    cond_dim=cond_dim,
                    device=args.device,
                    sample_steps=args.sample_steps,
                    use_ema=args.use_ema,
                    num_samples=args.num_action_samples,
                    temperature=args.temperature,
                )
                chunk_exec = chunk_all[: int(args.action_chunk_size)].astype(np.float32)
                if args.rtc_prefix_blend:
                    chunk_exec = blend_with_prefix(chunk_exec, prev_leftover, inference_delay)
                with infer_lock:
                    infer_state["chunk"] = chunk_exec
                    infer_state["ready"] = True
                    infer_state["error"] = None
                    infer_state["infer_dt"] = time.perf_counter() - t0
                    infer_state["running"] = False
            except Exception as e:
                with infer_lock:
                    infer_state["error"] = str(e)
                    infer_state["ready"] = False
                    infer_state["infer_dt"] = None
                    infer_state["running"] = False

        def maybe_start_inference(obs_hist_raw_snapshot, prev_leftover=None, inference_delay=0):
            with infer_lock:
                if infer_state["running"] or infer_state["ready"]:
                    return False
                infer_state["running"] = True
            th = threading.Thread(
                target=inference_worker,
                args=(obs_hist_raw_snapshot.copy(), prev_leftover, int(inference_delay)),
                daemon=True,
            )
            th.start()
            return True

        obs_hist_boot = np.concatenate(history, axis=0).astype(np.float32)
        maybe_start_inference(obs_hist_boot, prev_leftover=None, inference_delay=0)

        step = 0
        prev_loop_t = time.perf_counter()
        while step < int(args.max_steps) and not rospy.is_shutdown():
            now_t = time.perf_counter()
            loop_dt_samples.append(now_t - prev_loop_t)
            prev_loop_t = now_t

            publish_obstacle(obstacle_pub, obstacle_xyz, args.obstacle_radius)
            if ee_msg is not None:
                curr = parse_ee_position(ee_msg)

            curr_obs = np.concatenate([goal_xyz - curr, obstacle_xyz - curr], axis=0).astype(np.float32)
            history = [curr_obs] + history[:-1]

            if np.linalg.norm(curr - goal_xyz) <= args.goal_tol:
                reached = True
                break

            with infer_lock:
                ready = infer_state["ready"]
                err = infer_state["error"]
                chunk_ready = infer_state["chunk"]
                infer_dt_ready = infer_state["infer_dt"]
                if ready:
                    infer_state["ready"] = False
                    infer_state["chunk"] = None
                    infer_state["infer_dt"] = None

            if err is not None:
                rospy.logerr(f"Async inference failed: {err}")
                break

            if ready and chunk_ready is not None and len(chunk_ready) > 0:
                if infer_dt_ready is not None:
                    infer_dt_samples.append(float(infer_dt_ready))
                action_queue = deque(chunk_ready)
                current_chunk_actions = np.asarray(chunk_ready, dtype=np.float32)
                executed_from_current_chunk = 0

            with infer_lock:
                running_or_ready = infer_state["running"] or infer_state["ready"]
            if (len(action_queue) <= int(args.chunk_prefetch_steps)) and (not running_or_ready):
                obs_hist_raw = np.concatenate(history, axis=0).astype(np.float32)
                prev_leftover = None
                inference_delay = 0
                if current_chunk_actions is not None:
                    inference_delay = int(executed_from_current_chunk)
                    if executed_from_current_chunk < len(current_chunk_actions):
                        prev_leftover = current_chunk_actions[executed_from_current_chunk:].copy()
                maybe_start_inference(obs_hist_raw, prev_leftover=prev_leftover, inference_delay=inference_delay)

            if len(action_queue) > 0:
                act = action_queue.popleft().astype(np.float32)
                if args.max_action_norm > 0:
                    n = float(np.linalg.norm(act))
                    if n > args.max_action_norm:
                        act = act * (args.max_action_norm / (n + 1e-8))

                target_xyz = curr + act
                publish_target(target_pub, target_xyz)
                if args.live_plot and args.live_plotter is not None:
                    args.live_plotter.update(curr, target_xyz, goal_xyz, obstacle_xyz, args.obstacle_radius)

                exec_traj.append(curr.copy())
                executed_from_current_chunk += 1
                step += 1
            else:
                target_xyz = curr.copy()
                publish_target(target_pub, target_xyz)
                if args.live_plot and args.live_plotter is not None:
                    args.live_plotter.update(curr, target_xyz, goal_xyz, obstacle_xyz, args.obstacle_radius)

            rospy.loginfo_throttle(
                1.0,
                f"step={step} q={len(action_queue)} goal_err={np.linalg.norm(curr - goal_xyz):.4f} "
                f"obs_dist={(np.linalg.norm(curr - obstacle_xyz) - args.obstacle_radius):.4f}",
            )
            rate.sleep()

    final_target = goal_xyz.copy()
    for _ in range(int(args.publish_hold_steps)):
        if rospy.is_shutdown():
            break
        publish_obstacle(obstacle_pub, obstacle_xyz, args.obstacle_radius)
        publish_target(target_pub, final_target)
        if ee_msg is not None and args.live_plot and args.live_plotter is not None:
            curr = parse_ee_position(ee_msg)
            args.live_plotter.update(curr, final_target, goal_xyz, obstacle_xyz, args.obstacle_radius)
        rate.sleep()

    exec_traj = np.asarray(exec_traj, dtype=np.float32)
    print("===== Deployment Summary =====")
    print(f"reached_goal: {bool(reached)}")
    print(f"executed_steps: {len(exec_traj)}")
    print(f"final_goal_error: {float(np.linalg.norm(curr - goal_xyz)):.6f}")
    print(f"min_distance_to_obstacle_surface: {float(np.min(np.linalg.norm(exec_traj - obstacle_xyz[None, :], axis=1) - args.obstacle_radius)):.6f}")

    if len(loop_dt_samples) > 0:
        loop_dt_arr = np.asarray(loop_dt_samples, dtype=np.float64)
        mean_loop_dt = float(loop_dt_arr.mean())
        p95_loop_dt = float(np.percentile(loop_dt_arr, 95.0))
        mean_hz = 1.0 / max(mean_loop_dt, 1e-8)
        overrun_ratio = float((loop_dt_arr > target_dt).mean())
        print(f"target_control_hz: {float(args.control_hz):.3f} (target_dt={target_dt:.4f}s)")
        print(f"measured_loop_dt_mean: {mean_loop_dt:.4f}s (measured_hz={mean_hz:.3f})")
        print(f"measured_loop_dt_p95: {p95_loop_dt:.4f}s")
        print(f"control_overrun_ratio: {overrun_ratio:.3f}")

    if len(infer_dt_samples) > 0:
        infer_dt_arr = np.asarray(infer_dt_samples, dtype=np.float64)
        print(f"inference_dt_mean: {float(infer_dt_arr.mean()):.4f}s")
        print(f"inference_dt_p95: {float(np.percentile(infer_dt_arr, 95.0)):.4f}s")

    if len(settle_dt_samples) > 0:
        settle_dt_arr = np.asarray(settle_dt_samples, dtype=np.float64)
        print(f"step_settle_dt_mean: {float(settle_dt_arr.mean()):.4f}s")
        print(f"step_settle_dt_p95: {float(np.percentile(settle_dt_arr, 95.0)):.4f}s")

    if args.live_plot and args.live_plotter is not None:
        try:
            args.live_plotter.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()