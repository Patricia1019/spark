#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import rospy
import torch
from std_msgs.msg import Float64MultiArray

import pdb

# Allow running this script from the spark example folder without extra PYTHONPATH setup.
REPO_ROOT = Path(__file__).resolve().parents[3]
CLEAN_DIFFUSER_ROOT = REPO_ROOT / "CleanDiffuser"
if str(CLEAN_DIFFUSER_ROOT) not in sys.path:
    sys.path.insert(0, str(CLEAN_DIFFUSER_ROOT))

from cleandiffuser.diffusion import DiscreteDiffusionSDE
from cleandiffuser.nn_diffusion import JannerUNet1d

EE_TOPIC = "/gen3_2f/robot_ee_pose"
TARGET_TOPIC = "/gen3_2f/robot_target"

ee_msg = None


class LiveYZPlot:
    def __init__(self, trail_len=300, xlim=(-0.5, 0.5), ylim=(0.2, 0.9)):
        import matplotlib.pyplot as plt

        self.plt = plt
        self.trail_len = int(trail_len)
        self.trail_y = []
        self.trail_z = []

        self.plt.ion()
        self.fig, self.ax = self.plt.subplots(figsize=(6, 6))
        self.ax.set_title("Gen3 EE vs Nominal in YZ Plane")
        self.ax.set_xlabel("Y (m)")
        self.ax.set_ylabel("Z (m)")
        self.ax.set_xlim(*xlim)
        self.ax.set_ylim(*ylim)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.grid(True, alpha=0.3)

        (self.ee_point,) = self.ax.plot([], [], "bo", ms=6, label="EE")
        (self.ee_trail,) = self.ax.plot([], [], "b-", lw=1.0, alpha=0.6, label="EE trail")
        (self.target_point,) = self.ax.plot([], [], "go", ms=5, alpha=0.8, label="Target")
        (self.nominal_traj,) = self.ax.plot([], [], "k--", lw=1.5, alpha=0.9, label="Nominal traj")
        self.ax.legend(loc="upper right")

        self.fig.tight_layout()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def set_nominal_trajectory(self, y_seq, z_seq):
        self.nominal_traj.set_data(y_seq, z_seq)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def update(self, ee_xyz, target_xyz=None):
        y, z = float(ee_xyz[1]), float(ee_xyz[2])
        self.trail_y.append(y)
        self.trail_z.append(z)
        if len(self.trail_y) > self.trail_len:
            self.trail_y = self.trail_y[-self.trail_len:]
            self.trail_z = self.trail_z[-self.trail_len:]

        self.ee_point.set_data([y], [z])
        self.ee_trail.set_data(self.trail_y, self.trail_z)

        if target_xyz is not None:
            self.target_point.set_data([float(target_xyz[1])], [float(target_xyz[2])])

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def close(self):
        self.plt.ioff()
        self.plt.close(self.fig)


def ee_cb(msg):
    global ee_msg
    ee_msg = msg


def set_seed(seed: int):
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


def make_transform(x, y, z, R=None):
    T = np.eye(4, dtype=np.float32)
    if R is not None:
        T[:3, :3] = R.astype(np.float32)
    T[0, 3] = x
    T[1, 3] = y
    T[2, 3] = z
    return T


def publish_target(pub, xyz):
    T_target = make_transform(
        float(xyz[0]), float(xyz[1]), float(xyz[2]),
        R=np.eye(3, dtype=np.float32)
    )
    msg = Float64MultiArray()
    msg.data = T_target.reshape(-1).astype(np.float32).tolist()
    pub.publish(msg)


def limit_position_step(anchor_xyz, target_xyz, max_step):
    delta = target_xyz - anchor_xyz
    dist = np.linalg.norm(delta)
    if dist > max_step and dist > 1e-12:
        delta = delta / dist * max_step
    return anchor_xyz + delta


def wait_for_settle_at_target(pub, rate, target_xyz, args):
    global ee_msg

    stable_count = 0
    start_time = rospy.Time.now().to_sec()
    prev_pos = None
    prev_time = None

    while not rospy.is_shutdown():
        now = rospy.Time.now().to_sec()
        publish_target(pub, target_xyz)

        if ee_msg is None:
            rate.sleep()
            continue

        curr_pos = parse_ee_position(ee_msg)
        pos_err = np.linalg.norm(curr_pos - target_xyz)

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


def load_training_config(run_dir):
    path = os.path.join(run_dir, "train_config.json")
    if not os.path.exists(path):
        raise RuntimeError(f"Missing config: {path}")
    with open(path, "r") as f:
        return json.load(f)


def find_checkpoint(run_dir, ckpt_name=None):
    if ckpt_name is not None:
        p = os.path.join(run_dir, ckpt_name)
        if not os.path.exists(p):
            raise RuntimeError(f"Checkpoint not found: {p}")
        return p

    for name in ["diffusion_ckpt_best.pt", "diffusion_ckpt_latest.pt", "diffusion_ckpt_final.pt"]:
        p = os.path.join(run_dir, name)
        if os.path.exists(p):
            return p

    raise RuntimeError(f"No checkpoint found in {run_dir}")


def load_normalizer(run_dir):
    path = os.path.join(run_dir, "normalizer.npz")
    if not os.path.exists(path):
        raise RuntimeError(f"Missing normalizer: {path}")
    d = np.load(path)

    norm = {
        "obs_mean": d["obs_mean"].astype(np.float32),
        "obs_std": d["obs_std"].astype(np.float32),
        "act_mean": d["act_mean"].astype(np.float32),
        "act_std": d["act_std"].astype(np.float32),
        "cond_mean": d["cond_mean"].astype(np.float32),
        "cond_std": d["cond_std"].astype(np.float32),
    }

    action_mode = "delta"
    if "action_mode" in d:
        action_mode = "delta" if int(d["action_mode"][0]) == 0 else "absolute"

    return norm, action_mode


def normalize_obs(x, norm):
    return (x - norm["obs_mean"]) / norm["obs_std"]


def normalize_cond(x, norm):
    return (x - norm["cond_mean"]) / norm["cond_std"]


def denormalize_act(x, norm):
    return x * norm["act_std"] + norm["act_mean"]


def figure8_position(t, cond, phase=0.0):
    cx, cy, cz, ry, rz, signed_speed = [float(v) for v in cond]
    s = signed_speed * t + phase

    x = cx
    y = cy + ry * np.cos(s) / (1.0 + np.sin(s) ** 2)
    z = cz + 2.0 * rz * np.sin(s) * np.cos(s) / (1.0 + np.sin(s) ** 2)
    return np.asarray([x, y, z], dtype=np.float32)


def build_nominal_yz_trajectory(cond, phase, num_samples=400):
    speed = abs(float(cond[5]))
    if speed < 1e-8:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)

    period = 2.0 * np.pi / speed
    n = max(int(num_samples), 64)
    ts = np.linspace(0.0, period, n, endpoint=False, dtype=np.float32)

    ys = np.zeros((n,), dtype=np.float32)
    zs = np.zeros((n,), dtype=np.float32)
    for i, ti in enumerate(ts):
        xyz = figure8_position(t=float(ti), cond=cond, phase=phase)
        ys[i] = xyz[1]
        zs[i] = xyz[2]
    return ys, zs


def build_chunk_weights(horizon: int, mode: str = "linear", decay: float = 3.0):
    if horizon <= 1:
        return np.ones((1,), dtype=np.float32)

    x = np.linspace(0.0, 1.0, horizon, dtype=np.float32)

    if mode == "uniform":
        w = np.ones_like(x)
    elif mode == "linear":
        w = np.linspace(1.0, 1.0 / horizon, horizon, dtype=np.float32)
    elif mode == "exp":
        w = np.exp(-decay * x)
    else:
        raise ValueError(f"Unknown weight mode: {mode}")

    return w.astype(np.float32)


def build_agent_from_config(config, obs_dim, act_dim, cond_dim, device):
    horizon = int(config["horizon"])
    model_dim = int(config["model_dim"])
    dim_mult = list(config["dim_mult"])
    diffusion_steps = int(config["diffusion_steps"])
    ema_rate = float(config["ema_rate"])
    predict_noise = bool(config["predict_noise"])
    action_loss_weight = float(config.get("action_loss_weight", 1.0))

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
    loss_weight[:, obs_dim:obs_dim + act_dim] = action_loss_weight
    loss_weight[:, obs_dim + act_dim:] = 0.0

    agent = DiscreteDiffusionSDE(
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
    return agent


def load_cond_from_dataset(npz_path, episode_idx):
    d = np.load(npz_path)
    episode_ends = d["episode_ends"].astype(np.int64)
    if episode_idx < 0 or episode_idx >= len(episode_ends):
        raise IndexError(
            f"episode_idx={episode_idx} out of range, total episodes={len(episode_ends)}"
        )
    start = 0 if episode_idx == 0 else int(episode_ends[episode_idx - 1])
    cond = d["figure8_params"][start].astype(np.float32)
    return cond


def resolve_condition(args):
    if args.cond is not None:
        cond = np.asarray(args.cond, dtype=np.float32)
        if cond.shape != (6,):
            raise ValueError("--cond must provide exactly 6 values: cx cy cz ry rz signed_speed")
        return cond

    if args.data is None:
        raise RuntimeError("Provide either --cond or --data (to read figure8_params from dataset).")

    return load_cond_from_dataset(args.data, args.episode_idx)


@torch.no_grad()
def sample_chunk_avg(
    agent,
    obs_raw,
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

    obs_norm = normalize_obs(obs_raw.astype(np.float32), normalizer)
    cond_norm = normalize_cond(cond_raw.astype(np.float32), normalizer)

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
    sampled = sampled.detach().cpu().numpy()  # [N, H, D]

    pred_act_norm = sampled[:, :, obs_dim:obs_dim + act_dim]
    pred_act_norm_mean = pred_act_norm.mean(axis=0)
    pred_act_raw = denormalize_act(pred_act_norm_mean, normalizer)
    return pred_act_raw.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Deploy a trained figure-8 conditional diffusion policy to Gen3 simulation via ROS topics."
    )
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--ckpt", type=str, default=None)

    parser.add_argument("--data", type=str, default=None, help="Optional dataset to fetch figure8_params.")
    parser.add_argument("--episode_idx", type=int, default=0, help="Used only with --data.")
    parser.add_argument(
        "--cond",
        type=float,
        nargs=6,
        default=None,
        metavar=("CX", "CY", "CZ", "RY", "RZ", "SIGNED_SPEED"),
        help="Manual condition [cx cy cz ry rz signed_speed].",
    )

    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_ema", action="store_true")
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument(
        "--weight_mode",
        type=str,
        default="linear",
        choices=["uniform", "linear", "exp"],
        help="Chunk overlap weighting mode, aligned with visualize_full_figure8_diffusion_mp4.py.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=3.0,
        help="Decay for exp weighting mode.",
    )

    parser.add_argument("--hz", type=float, default=20.0)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--max_pos_step", type=float, default=0.01)
    parser.add_argument("--phase", type=float, default=0.0)
    parser.add_argument("--return_to_start", action="store_true")
    parser.add_argument("--return_to_start_after", action="store_true")

    parser.add_argument("--settle_timeout", type=float, default=8.0)
    parser.add_argument("--settle_stable_steps", type=int, default=10)
    parser.add_argument("--settle_pos_tol", type=float, default=0.008)
    parser.add_argument("--settle_lin_vel_tol", type=float, default=0.02)

    parser.add_argument("--live_plot", action="store_true")
    parser.add_argument("--live_plot_hz", type=float, default=20.0)
    parser.add_argument("--live_plot_trail_len", type=int, default=300)
    parser.add_argument("--live_plot_nominal_samples", type=int, default=400)
    parser.add_argument("--plot_y_min", type=float, default=-0.5)
    parser.add_argument("--plot_y_max", type=float, default=0.5)
    parser.add_argument("--plot_z_min", type=float, default=0.2)
    parser.add_argument("--plot_z_max", type=float, default=0.9)

    parser.add_argument(
        "--save_rollout",
        type=str,
        default="",
        help="Optional path to save deployment logs as NPZ.",
    )

    args, _ = parser.parse_known_args()

    set_seed(args.seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, using CPU.")
        args.device = "cpu"

    config = load_training_config(args.run_dir)
    ckpt_path = find_checkpoint(args.run_dir, args.ckpt)
    normalizer, action_mode_from_norm = load_normalizer(args.run_dir)
    action_mode = config.get("action_mode", action_mode_from_norm)

    if action_mode not in ["delta", "absolute"]:
        raise ValueError(f"Unsupported action_mode={action_mode}")

    cond_raw = resolve_condition(args)

    obs_dim = int(normalizer["obs_mean"].shape[0])
    act_dim = int(normalizer["act_mean"].shape[0])
    cond_dim = int(normalizer["cond_mean"].shape[0])

    agent = build_agent_from_config(
        config=config,
        obs_dim=obs_dim,
        act_dim=act_dim,
        cond_dim=cond_dim,
        device=args.device,
    )
    agent.load(ckpt_path)
    agent.eval()

    horizon = int(config["horizon"])
    chunk_weights = build_chunk_weights(
        horizon=horizon,
        mode=args.weight_mode,
        decay=args.weight_decay,
    )
    sample_steps = int(args.sample_steps) if args.sample_steps is not None else int(
        config.get("sampling_steps", config["diffusion_steps"])
    )

    rospy.init_node("gen3_diffusion_policy_deploy_sim")
    rospy.Subscriber(EE_TOPIC, Float64MultiArray, ee_cb, queue_size=100)
    target_pub = rospy.Publisher(TARGET_TOPIC, Float64MultiArray, queue_size=10)

    rate = rospy.Rate(args.hz)

    print(f"Waiting for {EE_TOPIC} ...")
    while not rospy.is_shutdown() and ee_msg is None:
        rate.sleep()

    if ee_msg is None:
        return

    obs_hist = []
    target_hist = []
    action_hist = []
    chunk_hist = []
    time_hist = []

    current_obs = parse_ee_position(ee_msg)
    prev_xyz_cmd = current_obs.copy()

    print("Starting policy deployment loop...")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Condition:  {cond_raw.tolist()}")
    print(f"Action mode: {action_mode}")

    nominal_start_xyz = figure8_position(t=0.0, cond=cond_raw, phase=args.phase)
    if args.return_to_start:
        print(f"Moving to nominal start pose: {nominal_start_xyz.tolist()}")
        settled = wait_for_settle_at_target(target_pub, rate, nominal_start_xyz, args)
        if not settled:
            print("Warning: start-pose settle timeout; continuing rollout.")

        # IMPORTANT: refresh state after moving to start
        if ee_msg is not None:
            current_obs = parse_ee_position(ee_msg)
        else:
            current_obs = nominal_start_xyz.copy()

        prev_xyz_cmd = current_obs.copy()
        chunk_hist = []

        print(f"Refreshed current_obs after settle: {current_obs.tolist()}")

    live_plot = None
    last_plot_t = 0.0
    if args.live_plot:
        try:
            live_plot = LiveYZPlot(
                trail_len=args.live_plot_trail_len,
                xlim=(args.plot_y_min, args.plot_y_max),
                ylim=(args.plot_z_min, args.plot_z_max),
            )
            nom_y, nom_z = build_nominal_yz_trajectory(
                cond=cond_raw,
                phase=args.phase,
                num_samples=args.live_plot_nominal_samples,
            )
            live_plot.set_nominal_trajectory(nom_y, nom_z)
        except Exception as ex:
            print(f"Live plot disabled: {ex}")
            live_plot = None

    for step in range(args.steps):
        if rospy.is_shutdown():
            break

        # make sure we use the freshest observation before sampling
        if ee_msg is not None:
            current_obs = parse_ee_position(ee_msg)

        pred_chunk = sample_chunk_avg(
            agent=agent,
            obs_raw=current_obs,
            cond_raw=cond_raw,
            normalizer=normalizer,
            horizon=horizon,
            obs_dim=obs_dim,
            act_dim=act_dim,
            cond_dim=cond_dim,
            device=args.device,
            sample_steps=sample_steps,
            use_ema=args.use_ema,
            num_samples=args.num_samples,
            temperature=args.temperature,
        )

        chunk_hist.append((step, pred_chunk))

        weighted_sum = np.zeros((act_dim,), dtype=np.float64)
        weighted_mass = 0.0
        active_chunks = []

        for start_step, chunk_action in chunk_hist:
            k = step - start_step
            if 0 <= k < horizon:
                w = float(chunk_weights[k])
                weighted_sum += w * chunk_action[k]
                weighted_mass += w
                active_chunks.append((start_step, chunk_action))

        chunk_hist = active_chunks

        if weighted_mass <= 0.0:
            raw_action = pred_chunk[0].astype(np.float32)
        else:
            raw_action = (weighted_sum / weighted_mass).astype(np.float32)

        if action_mode == "delta":
            raw_target_xyz = current_obs + raw_action
        else:
            raw_target_xyz = raw_action

        # IMPORTANT FIX:
        # clip wrt current measured pose, not prev command
        cmd_xyz = limit_position_step(current_obs, raw_target_xyz, args.max_pos_step)
        
        t_now = step / args.hz
        nom_xyz = figure8_position(t=t_now, cond=cond_raw, phase=args.phase)

        print(
            f"step={step:4d} "
            f"obs={current_obs} "
            f"pred={raw_target_xyz} "
            f"nom={nom_xyz} "
            f"|pred-nom|={np.linalg.norm(raw_target_xyz - nom_xyz):.4f} "
            f"|obs-nom|={np.linalg.norm(current_obs - nom_xyz):.4f}"
        )


        publish_target(target_pub, cmd_xyz)

        obs_hist.append(current_obs.copy())
        target_hist.append(cmd_xyz.copy())
        action_hist.append(raw_action.copy())
        time_hist.append(rospy.Time.now().to_sec())

        prev_xyz_cmd = cmd_xyz.copy()

        rate.sleep()

        if ee_msg is not None:
            current_obs = parse_ee_position(ee_msg)

        if live_plot is not None:
            now_plot = time.time()
            if now_plot - last_plot_t >= 1.0 / max(args.live_plot_hz, 1e-6):
                live_plot.update(ee_xyz=current_obs, target_xyz=cmd_xyz)
                last_plot_t = now_plot

        if (step + 1) % 50 == 0:
            err_cmd_obs = np.linalg.norm(current_obs - cmd_xyz)
            err_raw_obs = np.linalg.norm(current_obs - raw_target_xyz)
            print(
                f"step={step + 1:4d}  "
                f"|cmd-obs|={err_cmd_obs:.4f}  "
                f"|raw_target-obs|={err_raw_obs:.4f}"
            )

    print("Deployment finished.")

    if args.return_to_start_after:
        print(f"Returning to nominal start pose: {nominal_start_xyz.tolist()}")
        settled = wait_for_settle_at_target(target_pub, rate, nominal_start_xyz, args)
        if not settled:
            print("Warning: post-rollout start-pose settle timeout.")

    if live_plot is not None:
        live_plot.close()

    if args.save_rollout:
        os.makedirs(os.path.dirname(args.save_rollout) or ".", exist_ok=True)
        np.savez_compressed(
            args.save_rollout,
            ee_observations=np.asarray(obs_hist, dtype=np.float32),
            commanded_targets=np.asarray(target_hist, dtype=np.float32),
            model_actions=np.asarray(action_hist, dtype=np.float32),
            timestamps=np.asarray(time_hist, dtype=np.float64),
            chunk_weights=chunk_weights.astype(np.float32),
            condition=cond_raw.astype(np.float32),
            action_mode=np.asarray([0 if action_mode == "delta" else 1], dtype=np.int64),
            run_dir=np.asarray([args.run_dir]),
            checkpoint=np.asarray([ckpt_path]),
        )
        print(f"Saved rollout log to: {args.save_rollout}")


if __name__ == "__main__":
    main()