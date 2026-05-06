#!/usr/bin/env python3
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


SUMMARY_KEYS = [
    "reached_goal",
    "executed_steps",
    "task_completion_time_s",
    "final_goal_error",
    "min_distance_to_obstacle_surface",
    "target_control_hz",
    "measured_loop_dt_mean",
    "measured_hz",
    "measured_loop_dt_p95",
    "control_overrun_ratio",
    "inference_dt_mean",
    "inference_dt_p95",
    "step_settle_dt_mean",
    "step_settle_dt_p95",
]


def parse_bool(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def parse_float_value(value):
    return float(str(value).strip().split()[0].rstrip("s"))


def parse_summary(stdout):
    summary = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if key == "target_control_hz":
            # Example: "60.000 (target_dt=0.0167s)"
            summary["target_control_hz"] = parse_float_value(value)
            continue
        if key == "measured_loop_dt_mean":
            # Example: "0.0166s (measured_hz=60.072)"
            summary["measured_loop_dt_mean"] = parse_float_value(value)
            if "measured_hz=" in value:
                hz_str = value.split("measured_hz=", 1)[1].split(")", 1)[0]
                summary["measured_hz"] = float(hz_str)
            continue
        if key not in SUMMARY_KEYS:
            continue
        if key == "reached_goal":
            summary[key] = parse_bool(value)
        else:
            summary[key] = parse_float_value(value)
    return summary


def metric_stats(rows):
    stats = {}
    for key in SUMMARY_KEYS:
        values = []
        for row in rows:
            if row.get("returncode") != 0 or key not in row:
                continue
            value = row[key]
            if isinstance(value, bool):
                value = float(value)
            values.append(float(value))
        if not values:
            continue
        arr = np.asarray(values, dtype=np.float64)
        stats[key] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=0)),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "n": int(arr.shape[0]),
        }
    return stats


def add_arg(cmd, name, value):
    if value is None:
        return
    cmd.extend([name, str(value)])


def run_seed(args, run_idx):
    return args.seed + (run_idx % args.num_seeds)


def build_deploy_cmd(args, policy, run_idx, data_path, video_path):
    if policy == "diffusion":
        script = "spark/example/gen3/deploy_p2p_diffusion_policy_gen3_sim.py"
        ckpt = args.diffusion_ckpt
    elif policy == "koopman":
        script = "spark/example/gen3/deploy_p2p_koopman_policy_gen3_sim.py"
        ckpt = args.koopman_ckpt
    else:
        raise ValueError(f"Unknown policy: {policy}")

    cmd = [sys.executable, script]
    add_arg(cmd, "--ckpt", ckpt)
    add_arg(cmd, "--normalizer", args.normalizer)
    add_arg(cmd, "--train_config", args.train_config)

    add_arg(cmd, "--start_x", args.start_x)
    add_arg(cmd, "--start_y", args.start_y)
    add_arg(cmd, "--start_z", args.start_z)
    add_arg(cmd, "--goal_x", args.goal_x)
    add_arg(cmd, "--goal_y", args.goal_y)
    add_arg(cmd, "--goal_z", args.goal_z)
    add_arg(cmd, "--obstacle_x", args.obstacle_x)
    add_arg(cmd, "--obstacle_y", args.obstacle_y)
    add_arg(cmd, "--obstacle_z", args.obstacle_z)
    add_arg(cmd, "--obstacle_radius", args.obstacle_radius)

    add_arg(cmd, "--sample_steps", args.sample_steps)
    add_arg(cmd, "--num_action_samples", args.num_action_samples)
    add_arg(cmd, "--temperature", args.temperature)
    add_arg(cmd, "--max_action_norm", args.max_action_norm)
    add_arg(cmd, "--max_steps", args.max_steps)
    add_arg(cmd, "--goal_tol", args.goal_tol)
    add_arg(cmd, "--control_hz", args.control_hz)
    add_arg(cmd, "--action_chunk_size", args.action_chunk_size)
    add_arg(cmd, "--chunk_prefetch_steps", args.chunk_prefetch_steps)
    add_arg(cmd, "--rtc_execution_horizon", args.rtc_execution_horizon)
    add_arg(cmd, "--device", args.device)
    add_arg(cmd, "--seed", run_seed(args, run_idx))

    if args.use_ema:
        cmd.append("--use_ema")
    if args.step_settle_mode:
        cmd.append("--step_settle_mode")
        add_arg(cmd, "--step_reach_tol", args.step_reach_tol)
        add_arg(cmd, "--step_stable_steps", args.step_stable_steps)
        add_arg(cmd, "--step_reach_timeout", args.step_reach_timeout)
    if args.live_plot:
        cmd.append("--live_plot")
    if args.save_video:
        cmd.append("--save_video")
        add_arg(cmd, "--video_path", video_path)
        add_arg(cmd, "--video_fps", args.video_fps)
        add_arg(cmd, "--video_stride", args.video_stride)
        add_arg(cmd, "--video_max_frames", args.video_max_frames)

    cmd.append("--save_data")
    add_arg(cmd, "--data_path", data_path)
    return cmd


def run_command(cmd, cwd, log_path, tee_stdout):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    with log_path.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)
            log_f.write(line)
            log_f.flush()
            if tee_stdout:
                print(line, end="")
        returncode = proc.wait()
    return returncode, "".join(lines)


def write_csv(path, rows):
    fieldnames = [
        "policy",
        "run_idx",
        "returncode",
        "data_path",
        "video_path",
        "log_path",
        "seed",
    ] + SUMMARY_KEYS
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Repeat Gen3 P2P sim deployment and aggregate timing/trajectory data.")
    parser.add_argument("--num_runs", type=int, default=100)
    parser.add_argument("--policy", choices=["diffusion", "koopman", "both"], default="both")
    parser.add_argument("--output_dir", type=str, default="logs/p2p_repeated_eval")
    parser.add_argument("--tee_stdout", action="store_true", help="Print each deploy run's stdout while also saving logs.")
    parser.add_argument("--stop_on_failure", action="store_true")

    parser.add_argument("--diffusion_ckpt", type=str, default="results/p2pobstacle_diffusion_v1/diffusion_ckpt_best.pt")
    parser.add_argument("--koopman_ckpt", type=str, default="results/p2pobstacle_koopman_v1_s30/balanced/koopman_epoch200.pt")
    parser.add_argument("--normalizer", type=str, default="results/p2pobstacle_diffusion_v1/normalizer.npz")
    parser.add_argument("--train_config", type=str, default="results/p2pobstacle_diffusion_v1/train_config.json")

    parser.add_argument("--start_x", type=float, default=0.18)
    parser.add_argument("--start_y", type=float, default=0.15)
    parser.add_argument("--start_z", type=float, default=0.05)
    parser.add_argument("--goal_x", type=float, default=0.55)
    parser.add_argument("--goal_y", type=float, default=0.15)
    parser.add_argument("--goal_z", type=float, default=0.05)
    parser.add_argument("--obstacle_x", type=float, default=0.36)
    parser.add_argument("--obstacle_y", type=float, default=0.15)
    parser.add_argument("--obstacle_z", type=float, default=0.05)
    parser.add_argument("--obstacle_radius", type=float, default=0.06)

    parser.add_argument("--sample_steps", type=int, default=20)
    parser.add_argument("--num_action_samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_action_norm", type=float, default=0.05)
    parser.add_argument("--max_steps", type=int, default=2000)
    parser.add_argument("--goal_tol", type=float, default=0.03)
    parser.add_argument("--control_hz", type=float, default=80.0)
    parser.add_argument("--action_chunk_size", type=int, default=4)
    parser.add_argument("--chunk_prefetch_steps", type=int, default=1)
    parser.add_argument("--rtc_execution_horizon", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_seeds", type=int, default=5, help="Cycle through this many seeds across repeated runs.")
    parser.add_argument("--use_ema", action="store_true", default=True)
    parser.add_argument("--no_use_ema", action="store_false", dest="use_ema")

    parser.add_argument("--step_settle_mode", action="store_true", default=False)
    parser.add_argument("--no_step_settle_mode", action="store_false", dest="step_settle_mode")
    parser.add_argument("--step_reach_tol", type=float, default=0.008)
    parser.add_argument("--step_stable_steps", type=int, default=2)
    parser.add_argument("--step_reach_timeout", type=float, default=2.0)

    parser.add_argument("--live_plot", action="store_true", help="Enable live plot for each run. Off by default for clean timing.")
    parser.add_argument("--save_video", action="store_true", help="Save one video per run. Off by default for clean timing/storage.")
    parser.add_argument("--video_fps", type=float, default=20.0)
    parser.add_argument("--video_stride", type=int, default=5)
    parser.add_argument("--video_max_frames", type=int, default=2000)

    args = parser.parse_args()
    if args.num_runs < 1:
        raise ValueError("--num_runs must be >= 1")
    if args.num_seeds < 1:
        raise ValueError("--num_seeds must be >= 1")

    repo_dir = Path(__file__).resolve().parent
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_dir / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    policies = ["diffusion", "koopman"] if args.policy == "both" else [args.policy]
    rows = []
    started_at = time.strftime("%Y%m%d_%H%M%S")

    config_path = output_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)

    for run_idx in range(args.num_runs):
        for policy in policies:
            run_name = f"{policy}_run{run_idx:03d}"
            data_path = output_dir / "trajectories" / f"{run_name}.npz"
            video_path = output_dir / "videos" / f"{run_name}.mp4"
            log_path = output_dir / "logs" / f"{run_name}.log"
            cmd = build_deploy_cmd(args, policy, run_idx, data_path, video_path)

            print(f"[{run_idx + 1}/{args.num_runs}][{policy}] running")
            returncode, stdout = run_command(cmd, repo_dir, log_path, args.tee_stdout)
            summary = parse_summary(stdout)

            row = {
                "policy": policy,
                "run_idx": run_idx,
                "returncode": returncode,
                "data_path": str(data_path),
                "video_path": str(video_path) if args.save_video else "",
                "log_path": str(log_path),
                "seed": run_seed(args, run_idx),
            }
            row.update(summary)
            rows.append(row)

            write_csv(output_dir / "runs.csv", rows)
            stats_by_policy = {p: metric_stats([r for r in rows if r["policy"] == p]) for p in policies}
            manifest = {
                "started_at": started_at,
                "updated_at": time.strftime("%Y%m%d_%H%M%S"),
                "config_path": str(config_path),
                "runs_csv": str(output_dir / "runs.csv"),
                "stats_by_policy": stats_by_policy,
                "runs": rows,
            }
            with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2, sort_keys=True)

            if returncode != 0:
                print(f"[{run_idx + 1}/{args.num_runs}][{policy}] failed with returncode={returncode}; log={log_path}")
                if args.stop_on_failure:
                    raise SystemExit(returncode)
            else:
                task_time = row.get("task_completion_time_s", float("nan"))
                infer_time = row.get("inference_dt_mean", float("nan"))
                print(f"[{run_idx + 1}/{args.num_runs}][{policy}] done task_time={task_time:.4f}s inference_dt={infer_time:.4f}s")

    print(f"Saved per-run metrics: {output_dir / 'runs.csv'}")
    print(f"Saved aggregate summary: {output_dir / 'summary.json'}")
    print(f"Saved trajectories under: {output_dir / 'trajectories'}")


if __name__ == "__main__":
    main()
