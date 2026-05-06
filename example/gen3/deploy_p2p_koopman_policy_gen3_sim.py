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

from cleandiffuser.diffusion.koopman_net import (
    KoopmanDistiller,
    KDMKoopmanDistiller,
    KDMFactorizedDistiller,
    RegressionDistiller,
)


EE_TOPIC = "/gen3_2f/robot_ee_pose"
TARGET_TOPIC = "/gen3_2f/robot_target"
OBSTACLE_TOPIC = "/gen3_2f/human_state"

ee_msg = None


def resolve_video_path(video_path):
    if video_path == "":
        os.makedirs("logs", exist_ok=True)
        return os.path.join("logs", f"p2p_koopman_sim_viz_{time.strftime('%Y%m%d_%H%M%S')}.mp4")

    if video_path.endswith(os.sep) or os.path.isdir(video_path):
        os.makedirs(video_path, exist_ok=True)
        return os.path.join(video_path, f"p2p_koopman_sim_viz_{time.strftime('%Y%m%d_%H%M%S')}.mp4")

    root, ext = os.path.splitext(video_path)
    if ext == "":
        video_path = root + ".mp4"

    video_dir = os.path.dirname(video_path)
    if video_dir != "":
        os.makedirs(video_dir, exist_ok=True)
    return video_path


def resolve_data_path(data_path):
    if data_path == "":
        os.makedirs("logs", exist_ok=True)
        return os.path.join("logs", f"p2p_koopman_sim_data_{time.strftime('%Y%m%d_%H%M%S')}.npz")

    if data_path.endswith(os.sep) or os.path.isdir(data_path):
        os.makedirs(data_path, exist_ok=True)
        return os.path.join(data_path, f"p2p_koopman_sim_data_{time.strftime('%Y%m%d_%H%M%S')}.npz")

    root, ext = os.path.splitext(data_path)
    if ext == "":
        data_path = root + ".npz"

    data_dir = os.path.dirname(data_path)
    if data_dir != "":
        os.makedirs(data_dir, exist_ok=True)
    return data_path


def append_run_sample(run_data, task_start_t, step, curr_xyz, target_xyz, action, action_available):
    action_arr = np.full((3,), np.nan, dtype=np.float32)
    if action is not None:
        action = np.asarray(action, dtype=np.float32)
        action_arr[: min(3, action.shape[0])] = action[: min(3, action.shape[0])]

    run_data.append(
        {
            "t_s": float(time.perf_counter() - task_start_t),
            "step": int(step),
            "ee_xyz": np.asarray(curr_xyz, dtype=np.float32).copy(),
            "target_xyz": np.asarray(target_xyz, dtype=np.float32).copy(),
            "action_xyz": action_arr,
            "action_available": bool(action_available),
        }
    )


def save_run_data(data_path, run_data, summary):
    if data_path is None:
        return

    if len(run_data) == 0:
        t_s = np.zeros((0,), dtype=np.float64)
        step = np.zeros((0,), dtype=np.int32)
        ee_xyz = np.zeros((0, 3), dtype=np.float32)
        target_xyz = np.zeros((0, 3), dtype=np.float32)
        action_xyz = np.zeros((0, 3), dtype=np.float32)
        action_available = np.zeros((0,), dtype=bool)
    else:
        t_s = np.asarray([r["t_s"] for r in run_data], dtype=np.float64)
        step = np.asarray([r["step"] for r in run_data], dtype=np.int32)
        ee_xyz = np.asarray([r["ee_xyz"] for r in run_data], dtype=np.float32)
        target_xyz = np.asarray([r["target_xyz"] for r in run_data], dtype=np.float32)
        action_xyz = np.asarray([r["action_xyz"] for r in run_data], dtype=np.float32)
        action_available = np.asarray([r["action_available"] for r in run_data], dtype=bool)

    np.savez_compressed(
        data_path,
        t_s=t_s,
        step=step,
        ee_xyz=ee_xyz,
        target_xyz=target_xyz,
        action_xyz=action_xyz,
        action_available=action_available,
        goal_xyz=np.asarray(summary["goal_xyz"], dtype=np.float32),
        obstacle_xyz=np.asarray(summary["obstacle_xyz"], dtype=np.float32),
        obstacle_radius=np.asarray([summary["obstacle_radius"]], dtype=np.float32),
        start_xyz=np.asarray(summary["start_xyz"], dtype=np.float32),
        reached_goal=np.asarray([summary["reached_goal"]], dtype=bool),
        task_completion_time_s=np.asarray([summary["task_completion_time_s"]], dtype=np.float64),
        final_goal_error=np.asarray([summary["final_goal_error"]], dtype=np.float64),
        min_distance_to_obstacle_surface=np.asarray([summary["min_distance_to_obstacle_surface"]], dtype=np.float64),
    )
    print(f"Saved deployment data: {data_path} ({len(run_data)} samples)")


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
        self.ax.set_title("Gen3 Koopman Policy Deployment (3D)")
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


def synchronize_if_cuda(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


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


def build_obs_token(curr_xyz, goal_xyz, obstacle_xyz, raw_obs_dim):
    if int(raw_obs_dim) == 4:
        return np.concatenate([goal_xyz[:2] - curr_xyz[:2], obstacle_xyz[:2] - curr_xyz[:2]], axis=0).astype(np.float32)
    if int(raw_obs_dim) == 6:
        return np.concatenate([goal_xyz - curr_xyz, obstacle_xyz - curr_xyz], axis=0).astype(np.float32)
    raise ValueError(f"Unsupported raw_obs_dim={raw_obs_dim}. Expected 4 (xy) or 6 (xyz).")


def compose_target_xyz(curr_xyz, act, commanded_z):
    target_xyz = curr_xyz.copy()
    if int(act.shape[0]) == 2:
        target_xyz[:2] = curr_xyz[:2] + act
        target_xyz[2] = float(commanded_z)
        return target_xyz
    if int(act.shape[0]) == 3:
        target_xyz = curr_xyz + act
        target_xyz[2] = float(commanded_z)
        return target_xyz
    raise ValueError(f"Unsupported action dim={act.shape[0]}. Expected 2 or 3.")


def build_koopman_model(model_type, input_dim, horizon, latent_dim, num_iters, spectral_penalty_coef, device):
    if model_type == "koopman":
        return KoopmanDistiller(
            input_dim=input_dim,
            horizon=horizon,
            latent_dim=latent_dim,
            num_iters=num_iters,
            spectral_penalty_coef=spectral_penalty_coef,
            detach_clean=True,
        ).to(device)
    if model_type == "regression":
        return RegressionDistiller(
            input_dim=input_dim,
            horizon=horizon,
            latent_dim=latent_dim,
            num_iters=num_iters,
            detach_clean=True,
        ).to(device)
    if model_type == "kdm":
        return KDMKoopmanDistiller(
            input_dim=input_dim,
            horizon=horizon,
            latent_dim=latent_dim,
            num_iters=num_iters,
            detach_clean=False,
            shared_encoder=False,
            noisy_latent=0.2,
        ).to(device)
    if model_type == "kdmf":
        return KDMFactorizedDistiller(
            input_dim=input_dim,
            horizon=horizon,
            latent_dim=latent_dim,
            num_iters=num_iters,
            spectral_penalty_coef=spectral_penalty_coef,
            detach_clean=False,
            shared_encoder=False,
            noisy_latent=0.2,
        ).to(device)
    raise ValueError(f"Unknown model_type={model_type}. Expected: koopman, kdm, kdmf, regression.")


def predict_action_chunk(
    student,
    obs_hist_raw,
    cond_raw,
    normalizer,
    horizon,
    obs_dim,
    act_dim,
    cond_dim,
    device,
    num_candidates,
    action_chunk_size,
    return_timing=False,
):
    """Run Koopman forward pass and return action chunk of shape [action_chunk_size, act_dim]."""
    input_dim = obs_dim + act_dim + cond_dim
    chunk_len = min(int(action_chunk_size), horizon)

    obs_norm = normalize_obs(obs_hist_raw[None, :], normalizer)[0]
    cond_norm = normalize_cond(cond_raw[None, :], normalizer)[0] if cond_dim > 0 else np.zeros((0,), dtype=np.float32)

    prior = np.zeros((num_candidates, horizon, input_dim), dtype=np.float32)
    prior[:, 0, :obs_dim] = obs_norm[None, :]
    if cond_dim > 0:
        prior[:, :, obs_dim + act_dim:] = cond_norm[None, None, :]

    prior_t = torch.tensor(prior, device=device)
    infer_wall_t0 = time.perf_counter()
    infer_thread_cpu_t0 = time.thread_time()
    use_cuda_event_timing = str(device).startswith("cuda") and torch.cuda.is_available()
    cuda_start_event = None
    cuda_end_event = None
    if use_cuda_event_timing:
        cuda_start_event = torch.cuda.Event(enable_timing=True)
        cuda_end_event = torch.cuda.Event(enable_timing=True)
        cuda_start_event.record()
    with torch.no_grad():
        x_pred = student(prior_t)
    infer_model_dt_s = None
    if use_cuda_event_timing:
        cuda_end_event.record()
        torch.cuda.synchronize()
        infer_model_dt_s = float(cuda_start_event.elapsed_time(cuda_end_event) / 1000.0)
    else:
        infer_model_dt_s = float(time.perf_counter() - infer_wall_t0)

    # x_pred: [num_candidates, horizon, input_dim]
    acts_norm = x_pred[:, :chunk_len, obs_dim:obs_dim + act_dim].detach().cpu().numpy().astype(np.float32)
    # acts_norm: [num_candidates, chunk_len, act_dim]

    # Average across candidate dimension.
    act_norm_chunk = acts_norm.mean(axis=0)  # [chunk_len, act_dim]
    act_chunk = denormalize_act(act_norm_chunk, normalizer)
    if return_timing:
        timing = {
            "model_dt_s": infer_model_dt_s,
            "infer_wall_dt_s": float(time.perf_counter() - infer_wall_t0),
            "thread_cpu_dt_s": float(time.thread_time() - infer_thread_cpu_t0),
            "used_cuda_event_timing": bool(use_cuda_event_timing),
        }
        return act_chunk, timing
    return act_chunk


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
            if getattr(args, "_run_data", None) is not None:
                append_run_sample(
                    args._run_data,
                    args._task_start_t,
                    args._current_step,
                    curr,
                    target_xyz,
                    action=getattr(args, "_current_action", None),
                    action_available=True,
                )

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
    parser = argparse.ArgumentParser(description="Deploy trained p2p Koopman policy in Gen3 simulation.")

    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--normalizer", type=str, default="")
    parser.add_argument("--train_config", type=str, default="")

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)

    # Koopman model parameters
    parser.add_argument("--model_type", type=str, default="koopman", choices=["koopman", "kdm", "kdmf", "regression"])
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--latent_dim", type=int, default=512)
    parser.add_argument("--num_iters", type=int, default=1)
    parser.add_argument("--spectral_penalty_coef", type=float, default=0.01)
    # Kept for CLI compatibility with diffusion deploy script (unused by Koopman model)
    parser.add_argument("--model_dim", type=int, default=64)
    parser.add_argument("--dim_mult", type=int, nargs="+", default=[1, 2, 2])
    parser.add_argument("--diffusion_steps", type=int, default=50)
    parser.add_argument("--ema_rate", type=float, default=0.995)
    parser.add_argument("--predict_noise", action="store_true")

    # Inference parameters
    parser.add_argument("--num_candidates", type=int, default=64)
    parser.add_argument("--sample_steps", type=int, default=40)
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
    parser.add_argument("--command_z", type=float, default=None, help="Manual Z to command during rollout. If unset, uses start_z if provided else current EE z.")

    # Point A of the trajectory. If not provided, falls back to current EE pose.
    parser.add_argument("--start_x", type=float, default=None)
    parser.add_argument("--start_y", type=float, default=None)
    parser.add_argument("--start_z", type=float, default=None)

    parser.add_argument("--obstacle_x", type=float, required=True)
    parser.add_argument("--obstacle_y", type=float, required=True)
    parser.add_argument("--obstacle_z", type=float, required=True)
    parser.add_argument("--obstacle_radius", type=float, default=0.06)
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
    parser.add_argument("--video_path", type=str, default="", help="Output MP4 path. Defaults to logs/p2p_koopman_sim_viz_<timestamp>.mp4")
    parser.add_argument("--video_fps", type=float, default=20.0)
    parser.add_argument("--video_stride", type=int, default=5, help="Record every N live-plot updates to limit memory and file size.")
    parser.add_argument("--video_max_frames", type=int, default=2000)
    parser.add_argument("--save_data", action="store_true", help="Save per-run trajectory and timing data as a compressed NPZ file.")
    parser.add_argument("--data_path", type=str, default="", help="Output NPZ path. Defaults to logs/p2p_koopman_sim_data_<timestamp>.npz")
    parser.set_defaults(use_far_obstacle_while_return_start=True)

    args = parser.parse_args()
    if args.action_chunk_size < 1:
        raise ValueError("--action_chunk_size must be >= 1")
    if args.chunk_prefetch_steps < 0:
        raise ValueError("--chunk_prefetch_steps must be >= 0")
    if args.rtc_execution_horizon < 1:
        raise ValueError("--rtc_execution_horizon must be >= 1")
    if args.save_video:
        args.live_plot = True
    args.data_save_path = resolve_data_path(args.data_path) if args.save_data else None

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
        args.latent_dim = int(cfg.get("latent_dim", args.latent_dim))
        args.num_iters = int(cfg.get("num_iters", args.num_iters))
        args.model_type = str(cfg.get("model_type", args.model_type))

    normalizer = load_normalizer(args.normalizer)
    history_window = int(normalizer["history_window"])
    raw_obs_dim = int(normalizer.get("raw_obs_dim", 6))
    obs_dim_from_norm = int(normalizer["obs_mean"].shape[0])
    obs_dim = history_window * raw_obs_dim
    if obs_dim != obs_dim_from_norm:
        obs_dim = obs_dim_from_norm
    act_dim = int(normalizer["act_mean"].shape[0])
    cond_dim = int(normalizer["cond_mean"].shape[0])
    input_dim = obs_dim + act_dim + cond_dim

    student = build_koopman_model(
        model_type=args.model_type,
        input_dim=input_dim,
        horizon=args.horizon,
        latent_dim=args.latent_dim,
        num_iters=args.num_iters,
        spectral_penalty_coef=args.spectral_penalty_coef,
        device=args.device,
    )
    student.load_state_dict(torch.load(args.ckpt, map_location=args.device))
    student.eval()

    goal_xyz = np.array([args.goal_x, args.goal_y, args.goal_z], dtype=np.float32)
    obstacle_xyz = np.array([args.obstacle_x, args.obstacle_y, args.obstacle_z], dtype=np.float32)
    far_obstacle_xyz = np.array([args.far_obstacle_x, args.far_obstacle_y, args.far_obstacle_z], dtype=np.float32)
    args.goal_xyz = goal_xyz

    rospy.init_node("deploy_p2p_koopman_policy_gen3", anonymous=True)
    rospy.Subscriber(EE_TOPIC, Float64MultiArray, ee_cb, queue_size=1)
    target_pub = rospy.Publisher(TARGET_TOPIC, Float64MultiArray, queue_size=1)
    obstacle_pub = rospy.Publisher(args.obstacle_topic, Float64MultiArray, queue_size=1, latch=True)

    rospy.loginfo(
        "Obstacle publish config: topic=%s xyz=(%.3f, %.3f, %.3f) radius=%.3f",
        args.obstacle_topic,
        float(obstacle_xyz[0]),
        float(obstacle_xyz[1]),
        float(obstacle_xyz[2]),
        float(args.obstacle_radius),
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
    if args.data_save_path is not None:
        rospy.loginfo("Deployment data recording enabled: %s", args.data_save_path)

    if not wait_for_first_ee(args.wait_for_ee_timeout):
        raise RuntimeError("Timed out waiting for /gen3_2f/robot_ee_pose")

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
    command_z = float(args.command_z) if args.command_z is not None else float(start_xyz[2])
    if args.command_z is None:
        rospy.logwarn("--command_z not provided; using start_z/current z = %.3f", command_z)
    else:
        rospy.loginfo("Using manual commanded z = %.3f", command_z)

    start_xyz[2] = command_z
    goal_xyz[2] = command_z

    obs0 = build_obs_token(curr, goal_xyz, obstacle_xyz, raw_obs_dim)
    history = [obs0.copy() for _ in range(history_window)]

    cond = np.zeros((cond_dim,), dtype=np.float32)
    rate = rospy.Rate(float(args.control_hz))
    reached = False
    exec_traj = [curr.copy()]

    target_dt = 1.0 / max(float(args.control_hz), 1e-6)
    loop_dt_samples = []
    infer_dt_samples = []
    infer_model_dt_samples = []
    infer_thread_cpu_dt_samples = []
    settle_dt_samples = []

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

    for _ in range(int(args.obstacle_warmup_steps)):
        if rospy.is_shutdown():
            break
        publish_obstacle(obstacle_pub, obstacle_xyz, args.obstacle_radius)
        rate.sleep()

    obs0 = build_obs_token(curr, goal_xyz, obstacle_xyz, raw_obs_dim)
    history = [obs0.copy() for _ in range(history_window)]

    task_start_t = time.perf_counter()
    run_data = []
    args._run_data = run_data
    args._task_start_t = task_start_t
    args._current_step = 0
    args._current_action = None
    append_run_sample(run_data, task_start_t, 0, curr, curr, action=None, action_available=False)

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

            curr_obs = build_obs_token(curr, goal_xyz, obstacle_xyz, raw_obs_dim)
            history = [curr_obs] + history[:-1]

            if np.linalg.norm(curr - goal_xyz) <= args.goal_tol:
                reached = True
                break

            obs_hist_raw = np.concatenate(history, axis=0).astype(np.float32)
            synchronize_if_cuda(args.device)
            inf_t0 = time.perf_counter()
            act_chunk, infer_timing = predict_action_chunk(
                student=student,
                obs_hist_raw=obs_hist_raw,
                cond_raw=cond,
                normalizer=normalizer,
                horizon=args.horizon,
                obs_dim=obs_dim,
                act_dim=act_dim,
                cond_dim=cond_dim,
                device=args.device,
                num_candidates=args.num_candidates,
                action_chunk_size=1,
                return_timing=True,
            )
            synchronize_if_cuda(args.device)
            infer_dt_samples.append(time.perf_counter() - inf_t0)
            if infer_timing.get("model_dt_s") is not None:
                infer_model_dt_samples.append(float(infer_timing["model_dt_s"]))
            if infer_timing.get("thread_cpu_dt_s") is not None:
                infer_thread_cpu_dt_samples.append(float(infer_timing["thread_cpu_dt_s"]))

            act = act_chunk[0].astype(np.float32)
            if args.max_action_norm > 0:
                n = float(np.linalg.norm(act))
                if n > args.max_action_norm:
                    act = act * (args.max_action_norm / (n + 1e-8))

            target_xyz = compose_target_xyz(curr, act, command_z)
            settle_t0 = time.perf_counter()
            args._current_step = step
            args._current_action = act.copy()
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
            args._current_step = step
            args._current_action = None
            append_run_sample(run_data, task_start_t, step, curr, target_xyz, action=act, action_available=True)

            if not settled:
                rospy.logwarn_throttle(1.0, "Step settle timeout; continuing with latest measured state")

            rospy.loginfo_throttle(
                1.0,
                f"step={step} goal_err={np.linalg.norm(curr - goal_xyz):.4f} "
                f"obs_dist={(np.linalg.norm(curr - obstacle_xyz) - args.obstacle_radius):.4f}",
            )

    else:

        infer_state = {
            "running": False,
            "ready": False,
            "chunk": None,
            "error": None,
            "infer_dt": None,
            "infer_model_dt": None,
            "infer_thread_cpu_dt": None,
        }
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
                synchronize_if_cuda(args.device)
                t0 = time.perf_counter()
                chunk_all, infer_timing = predict_action_chunk(
                    student=student,
                    obs_hist_raw=obs_hist_raw_snapshot,
                    cond_raw=cond,
                    normalizer=normalizer,
                    horizon=args.horizon,
                    obs_dim=obs_dim,
                    act_dim=act_dim,
                    cond_dim=cond_dim,
                    device=args.device,
                    num_candidates=args.num_candidates,
                    action_chunk_size=args.action_chunk_size,
                    return_timing=True,
                )
                synchronize_if_cuda(args.device)
                chunk_exec = chunk_all[: int(args.action_chunk_size)].astype(np.float32)
                if args.rtc_prefix_blend:
                    chunk_exec = blend_with_prefix(chunk_exec, prev_leftover, inference_delay)
                with infer_lock:
                    infer_state["chunk"] = chunk_exec
                    infer_state["ready"] = True
                    infer_state["error"] = None
                    infer_state["infer_dt"] = time.perf_counter() - t0
                    infer_state["infer_model_dt"] = (
                        float(infer_timing["model_dt_s"]) if infer_timing.get("model_dt_s") is not None else None
                    )
                    infer_state["infer_thread_cpu_dt"] = (
                        float(infer_timing["thread_cpu_dt_s"]) if infer_timing.get("thread_cpu_dt_s") is not None else None
                    )
                    infer_state["running"] = False
            except Exception as e:
                with infer_lock:
                    infer_state["error"] = str(e)
                    infer_state["ready"] = False
                    infer_state["infer_dt"] = None
                    infer_state["infer_model_dt"] = None
                    infer_state["infer_thread_cpu_dt"] = None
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

            curr_obs = build_obs_token(curr, goal_xyz, obstacle_xyz, raw_obs_dim)
            history = [curr_obs] + history[:-1]

            if np.linalg.norm(curr - goal_xyz) <= args.goal_tol:
                reached = True
                break

            with infer_lock:
                ready = infer_state["ready"]
                err = infer_state["error"]
                chunk_ready = infer_state["chunk"]
                infer_dt_ready = infer_state["infer_dt"]
                infer_model_dt_ready = infer_state["infer_model_dt"]
                infer_thread_cpu_dt_ready = infer_state["infer_thread_cpu_dt"]
                if ready:
                    infer_state["ready"] = False
                    infer_state["chunk"] = None
                    infer_state["infer_dt"] = None
                    infer_state["infer_model_dt"] = None
                    infer_state["infer_thread_cpu_dt"] = None

            if err is not None:
                rospy.logerr(f"Async inference failed: {err}")
                break

            if ready and chunk_ready is not None and len(chunk_ready) > 0:
                if infer_dt_ready is not None:
                    infer_dt_samples.append(float(infer_dt_ready))
                if infer_model_dt_ready is not None:
                    infer_model_dt_samples.append(float(infer_model_dt_ready))
                if infer_thread_cpu_dt_ready is not None:
                    infer_thread_cpu_dt_samples.append(float(infer_thread_cpu_dt_ready))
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

                target_xyz = compose_target_xyz(curr, act, command_z)
                publish_target(target_pub, target_xyz)
                if args.live_plot and args.live_plotter is not None:
                    args.live_plotter.update(curr, target_xyz, goal_xyz, obstacle_xyz, args.obstacle_radius)

                exec_traj.append(curr.copy())
                executed_from_current_chunk += 1
                step += 1
                append_run_sample(run_data, task_start_t, step, curr, target_xyz, action=act, action_available=True)
            else:
                target_xyz = curr.copy()
                publish_target(target_pub, target_xyz)
                if args.live_plot and args.live_plotter is not None:
                    args.live_plotter.update(curr, target_xyz, goal_xyz, obstacle_xyz, args.obstacle_radius)
                append_run_sample(run_data, task_start_t, step, curr, target_xyz, action=None, action_available=False)

            rospy.loginfo_throttle(
                1.0,
                f"step={step} q={len(action_queue)} goal_err={np.linalg.norm(curr - goal_xyz):.4f} "
                f"obs_dist={(np.linalg.norm(curr - obstacle_xyz) - args.obstacle_radius):.4f}",
            )
            rate.sleep()

    task_completion_time = time.perf_counter() - task_start_t

    final_target = goal_xyz.copy()
    for _ in range(int(args.publish_hold_steps)):
        if rospy.is_shutdown():
            break
        publish_obstacle(obstacle_pub, obstacle_xyz, args.obstacle_radius)
        publish_target(target_pub, final_target)
        if ee_msg is not None:
            curr = parse_ee_position(ee_msg)
        if args.live_plot and args.live_plotter is not None:
            args.live_plotter.update(curr, final_target, goal_xyz, obstacle_xyz, args.obstacle_radius)
        if ee_msg is not None:
            append_run_sample(run_data, task_start_t, step, curr, final_target, action=None, action_available=False)
        rate.sleep()

    exec_traj = np.asarray(exec_traj, dtype=np.float32)
    final_goal_error = float(np.linalg.norm(curr - goal_xyz))
    min_obstacle_clearance = float(np.min(np.linalg.norm(exec_traj - obstacle_xyz[None, :], axis=1) - args.obstacle_radius))
    print("===== Deployment Summary =====")
    print(f"reached_goal: {bool(reached)}")
    print(f"executed_steps: {len(exec_traj)}")
    print(f"task_completion_time_s: {task_completion_time:.6f}")
    print(f"final_goal_error: {final_goal_error:.6f}")
    print(f"min_distance_to_obstacle_surface: {min_obstacle_clearance:.6f}")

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

    if len(infer_model_dt_samples) > 0:
        infer_model_dt_arr = np.asarray(infer_model_dt_samples, dtype=np.float64)
        print(f"inference_model_dt_mean: {float(infer_model_dt_arr.mean()):.4f}s")
        print(f"inference_model_dt_p95: {float(np.percentile(infer_model_dt_arr, 95.0)):.4f}s")

    if len(infer_thread_cpu_dt_samples) > 0:
        infer_thread_cpu_dt_arr = np.asarray(infer_thread_cpu_dt_samples, dtype=np.float64)
        print(f"inference_thread_cpu_dt_mean: {float(infer_thread_cpu_dt_arr.mean()):.4f}s")
        print(f"inference_thread_cpu_dt_p95: {float(np.percentile(infer_thread_cpu_dt_arr, 95.0)):.4f}s")

    if len(infer_dt_samples) > 0:
        infer_dt_arr = np.asarray(infer_dt_samples, dtype=np.float64)
        print(f"inference_wall_dt_mean: {float(infer_dt_arr.mean()):.4f}s")
        print(f"inference_wall_dt_p95: {float(np.percentile(infer_dt_arr, 95.0)):.4f}s")

    if len(settle_dt_samples) > 0:
        settle_dt_arr = np.asarray(settle_dt_samples, dtype=np.float64)
        print(f"step_settle_dt_mean: {float(settle_dt_arr.mean()):.4f}s")
        print(f"step_settle_dt_p95: {float(np.percentile(settle_dt_arr, 95.0)):.4f}s")

    save_run_data(
        args.data_save_path,
        run_data,
        {
            "goal_xyz": goal_xyz,
            "obstacle_xyz": obstacle_xyz,
            "obstacle_radius": float(args.obstacle_radius),
            "start_xyz": start_xyz,
            "reached_goal": bool(reached),
            "task_completion_time_s": float(task_completion_time),
            "final_goal_error": final_goal_error,
            "min_distance_to_obstacle_surface": min_obstacle_clearance,
        },
    )

    if args.live_plot and args.live_plotter is not None:
        try:
            args.live_plotter.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
