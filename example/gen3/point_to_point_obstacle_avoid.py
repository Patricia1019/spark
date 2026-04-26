#!/usr/bin/env python3
"""
Generate synthetic point-to-point obstacle-avoidance trajectories (no robot simulation).

For each scene (start, end, obstacle), the script samples a random number of varied
trajectories and exports dataset transitions:
- observations
- actions
- next_observations
- distance_to_obstacle
plus metadata such as point_a, point_b, obstacle_params, scene_ids, profile_ids.
"""

import argparse
import os

import numpy as np

try:
    import matplotlib
    import matplotlib.pyplot as plt
except Exception:
    plt = None


def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-8:
        return np.zeros_like(v)
    return v / n


def smoothstep5(s):
    return 10.0 * (s ** 3) - 15.0 * (s ** 4) + 6.0 * (s ** 5)


def poly_bump(u):
    inside = np.abs(u) <= 1.0
    out = np.zeros_like(u, dtype=np.float32)
    out[inside] = (1.0 - (u[inside] ** 2)) ** 2
    return out


def project_to_line_segment(point, a, b):
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 < 1e-10:
        return a.copy(), 0.0
    t = float(np.dot(point - a, ab) / ab2)
    t = max(0.0, min(1.0, t))
    return a + t * ab, t


def obstacle_overlaps_shortest_path(a_xyz, b_xyz, obstacle_xyz, obstacle_radius, overlap_tolerance=0.0):
    proj, _ = project_to_line_segment(obstacle_xyz, a_xyz, b_xyz)
    d = float(np.linalg.norm(obstacle_xyz - proj))
    return d <= float(obstacle_radius + overlap_tolerance)


def bezier_cubic(P0, P1, P2, P3, n):
    t = np.linspace(0.0, 1.0, int(n), dtype=np.float32)[:, None]
    omt = 1.0 - t
    return (
        (omt ** 3) * P0[None, :]
        + 3.0 * (omt ** 2) * t * P1[None, :]
        + 3.0 * omt * (t ** 2) * P2[None, :]
        + (t ** 3) * P3[None, :]
    )


def min_clearance_3d(path_xyz, obstacle_xyz, obstacle_radius):
    d = np.linalg.norm(path_xyz - obstacle_xyz[None, :], axis=1)
    return float(d.min() - obstacle_radius)


def final_goal_error(path_xyz, goal_xyz):
    return float(np.linalg.norm(path_xyz[-1] - goal_xyz))


def build_bezier_path(a_xyz, b_xyz, obstacle_xyz, obstacle_radius, margin, side, n_points, tangent_gain):
    a = a_xyz.astype(np.float32)
    b = b_xyz.astype(np.float32)
    obs = obstacle_xyz.astype(np.float32)

    d = unit(b - a)
    if np.linalg.norm(d) < 1e-8:
        raise ValueError("A and B are too close.")

    n_xy = np.array([-d[1], d[0], 0.0], dtype=np.float32)
    if side == "right":
        n_xy = -n_xy

    safety_clearance = float(obstacle_radius + margin)
    detour = obs + n_xy * safety_clearance
    detour[2] = float(0.5 * (a[2] + b[2]))

    n_points = max(30, int(n_points))
    n1 = n_points // 2
    n2 = n_points - n1 + 1

    seg_len = float(np.linalg.norm(b - a))
    h = float(np.clip(seg_len * tangent_gain, 0.03, 0.25))

    c1 = a + d * h
    c2 = detour - d * h
    seg1 = bezier_cubic(a, c1, c2, detour, n1)

    c3 = detour + d * h
    c4 = b - d * h
    seg2 = bezier_cubic(detour, c3, c4, b, n2)

    path = np.concatenate([seg1[:-1], seg2], axis=0).astype(np.float32)
    path[0] = a
    path[-1] = b
    return path


def build_polynomial_path(
    a_xyz,
    b_xyz,
    obstacle_xyz,
    obstacle_radius,
    margin,
    avoid_mode,
    n_points,
    influence_width,
    max_amp_scale,
):
    a = a_xyz.astype(np.float32)
    b = b_xyz.astype(np.float32)
    obs = obstacle_xyz.astype(np.float32)

    seg_len = float(np.linalg.norm(b - a))
    if seg_len < 1e-6:
        raise ValueError("A and B are too close.")

    dxy = unit((b - a)[:2])
    nxy = np.array([-dxy[1], dxy[0]], dtype=np.float32)
    if avoid_mode == "right":
        nxy = -nxy

    _, s0 = project_to_line_segment(obs[:2], a[:2], b[:2])

    s = np.linspace(0.0, 1.0, max(30, int(n_points)), dtype=np.float32)
    sigma = smoothstep5(s).astype(np.float32)
    base = a[None, :] + sigma[:, None] * (b - a)[None, :]

    u = (s - float(s0)) / max(float(influence_width), 1e-3)
    bump = poly_bump(u)

    target_clearance = float(margin)
    amp = max(target_clearance, 0.03)
    max_amp = max(amp, float(max_amp_scale) * target_clearance)

    best_path = base.copy()
    for _ in range(12):
        p = base.copy()
        if avoid_mode in ["left", "right"]:
            p[:, :2] += (amp * bump)[:, None] * nxy[None, :]
        else:
            raise ValueError(f"Unknown avoid_mode: {avoid_mode}")

        best_path = p.astype(np.float32)
        # Keep endpoints anchored to scene start/goal.
        best_path[0] = a
        best_path[-1] = b
        if min_clearance_3d(best_path, obs, obstacle_radius) >= target_clearance:
            break
        amp = min(max_amp, amp * 1.25)

    return best_path


def endpoint_error_xy(path_xyz, target_xyz):
    return float(np.linalg.norm(path_xyz[-1, :2] - target_xyz[:2]))


def build_path_for_profile(profile_name, a_xyz, b_xyz, obstacle_xyz, args, settings):
    n_points = max(30, int(args.fixed_traj_len))

    if profile_name == "poly_left":
        return build_polynomial_path(
            a_xyz, b_xyz, obstacle_xyz,
            args.obstacle_radius, args.margin,
            avoid_mode="left",
            n_points=n_points,
            influence_width=settings["poly_influence_width"],
            max_amp_scale=settings["poly_max_amp_scale"],
        )

    if profile_name == "poly_right":
        return build_polynomial_path(
            a_xyz, b_xyz, obstacle_xyz,
            args.obstacle_radius, args.margin,
            avoid_mode="right",
            n_points=n_points,
            influence_width=settings["poly_influence_width"],
            max_amp_scale=settings["poly_max_amp_scale"],
        )

    if profile_name == "bezier_left":
        return build_bezier_path(
            a_xyz, b_xyz, obstacle_xyz,
            args.obstacle_radius, args.margin,
            side="left",
            n_points=n_points,
            tangent_gain=settings["tangent_gain"],
        )

    if profile_name == "bezier_right":
        return build_bezier_path(
            a_xyz, b_xyz, obstacle_xyz,
            args.obstacle_radius, args.margin,
            side="right",
            n_points=n_points,
            tangent_gain=settings["tangent_gain"],
        )

    raise ValueError(f"Unknown profile_name: {profile_name}")


def sample_trajectory_settings(rng, args):
    return {
        "poly_influence_width": float(rng.uniform(args.poly_influence_width_min, args.poly_influence_width_max)),
        "poly_max_amp_scale": float(rng.uniform(args.poly_max_amp_scale_min, args.poly_max_amp_scale_max)),
        "tangent_gain": float(rng.uniform(args.tangent_gain_min, args.tangent_gain_max)),
    }


def sample_start_end(rng, args):
    for _ in range(300):
        a = np.array([
            rng.uniform(args.xy_x_min, args.xy_x_max),
            rng.uniform(args.xy_y_min, args.xy_y_max),
            args.plane_z,
        ], dtype=np.float32)
        b = np.array([
            rng.uniform(args.xy_x_min, args.xy_x_max),
            rng.uniform(args.xy_y_min, args.xy_y_max),
            args.plane_z,
        ], dtype=np.float32)

        if np.linalg.norm(b - a) < args.min_start_end_distance:
            continue
        return a, b

    raise RuntimeError("Could not sample valid start/end points. Relax ranges or min_start_end_distance.")


def sample_obstacle_xyz(rng, args, a_xyz, b_xyz):
    for _ in range(500):
        o = np.array([
            rng.uniform(args.obs_x_min, args.obs_x_max),
            rng.uniform(args.obs_y_min, args.obs_y_max),
            args.plane_z,
        ], dtype=np.float32)

        if np.linalg.norm(o - a_xyz) < args.obstacle_endpoint_clearance:
            continue
        if np.linalg.norm(o - b_xyz) < args.obstacle_endpoint_clearance:
            continue
        if not obstacle_overlaps_shortest_path(
            a_xyz=a_xyz,
            b_xyz=b_xyz,
            obstacle_xyz=o,
            obstacle_radius=args.obstacle_radius,
            overlap_tolerance=args.path_overlap_tolerance,
        ):
            continue
        return o

    raise RuntimeError("Could not sample valid obstacle for this scene. Relax constraints/ranges.")


def _in_xy_bounds(pt_xyz, x_min, x_max, y_min, y_max, eps=1e-6):
    x = float(pt_xyz[0])
    y = float(pt_xyz[1])
    return (x_min - eps) <= x <= (x_max + eps) and (y_min - eps) <= y <= (y_max + eps)


def validate_scene_bounds(a_xyz, b_xyz, o_xyz, args):
    if not _in_xy_bounds(a_xyz, args.xy_x_min, args.xy_x_max, args.xy_y_min, args.xy_y_max):
        raise ValueError(f"Start point out of bounds: {a_xyz.tolist()}")
    if not _in_xy_bounds(b_xyz, args.xy_x_min, args.xy_x_max, args.xy_y_min, args.xy_y_max):
        raise ValueError(f"Target point out of bounds: {b_xyz.tolist()}")
    if not _in_xy_bounds(o_xyz, args.obs_x_min, args.obs_x_max, args.obs_y_min, args.obs_y_max):
        raise ValueError(f"Obstacle point out of bounds: {o_xyz.tolist()}")

    if abs(float(a_xyz[2]) - float(args.plane_z)) > 1e-6:
        raise ValueError(f"Start z is not fixed plane_z: z={float(a_xyz[2])}, plane_z={args.plane_z}")
    if abs(float(b_xyz[2]) - float(args.plane_z)) > 1e-6:
        raise ValueError(f"Target z is not fixed plane_z: z={float(b_xyz[2])}, plane_z={args.plane_z}")
    if abs(float(o_xyz[2]) - float(args.plane_z)) > 1e-6:
        raise ValueError(f"Obstacle z is not fixed plane_z: z={float(o_xyz[2])}, plane_z={args.plane_z}")


def path_to_transitions(path_xyz, obstacle_xyz, obstacle_radius):
    if len(path_xyz) < 2:
        return None

    obs = path_xyz[:-1].astype(np.float32)
    nxt = path_xyz[1:].astype(np.float32)
    act = (nxt - obs).astype(np.float32)
    dist = (np.linalg.norm(obs - obstacle_xyz[None, :], axis=1) - obstacle_radius).astype(np.float32)

    terminals = np.zeros((len(obs),), dtype=np.float32)
    terminals[-1] = 1.0

    return {
        "observations": obs,
        "actions": act,
        "next_observations": nxt,
        "distance_to_obstacle": dist,
        "terminals": terminals,
    }


def save_scene_visualizations(scene_records, viz_dir):
    if plt is None:
        print("[warn] matplotlib unavailable, skipping visualization export")
        return

    os.makedirs(viz_dir, exist_ok=True)

    # Save figures off-screen even when live visualization is enabled.
    was_interactive = plt.isinteractive()
    plt.ioff()

    try:
        for rec in scene_records:
            sid = rec["scene_id"]
            a = rec["a"]
            b = rec["b"]
            o = rec["obstacle"]
            r = rec["radius"]
            paths = rec["paths"]

            fig, ax = plt.subplots(figsize=(7, 6))
            for p in paths:
                alpha = 0.35 if len(paths) > 15 else 0.55
                ax.plot(p[:, 0], p[:, 1], color="tab:blue", linewidth=1.2, alpha=alpha)

            ax.scatter([a[0]], [a[1]], c="tab:green", s=35, label="start A")
            ax.scatter([b[0]], [b[1]], c="tab:red", s=35, label="end B")

            c = plt.Circle((o[0], o[1]), r, fill=False, color="tab:orange", linewidth=2.0, label="obstacle")
            ax.add_patch(c)
            ax.scatter([o[0]], [o[1]], c="tab:orange", s=22)

            ax.set_title(f"Scene {sid}: trajectories={len(paths)}")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("y (m)")
            ax.grid(True, alpha=0.25)
            ax.set_aspect("equal", adjustable="box")
            ax.legend(loc="best")

            out_path = os.path.join(viz_dir, f"scene_{sid:04d}_overlay.png")
            fig.tight_layout()
            fig.savefig(out_path, dpi=170)
            plt.close(fig)
    finally:
        if was_interactive:
            plt.ion()


def init_live_viewer(enabled):
    if (not enabled) or (plt is None):
        return None

    try:
        plt.ion()
        fig, ax = plt.subplots(figsize=(7, 6))
        return {
            "fig": fig,
            "ax": ax,
            "enabled": True,
        }
    except Exception:
        return None


def live_view_scene_start(viz, scene_id, a, b, o, radius):
    if viz is None:
        return

    ax = viz["ax"]
    ax.clear()

    ax.scatter([a[0]], [a[1]], c="tab:green", s=40, label="start A")
    ax.scatter([b[0]], [b[1]], c="tab:red", s=40, label="end B")

    c = plt.Circle((o[0], o[1]), radius, fill=False, color="tab:orange", linewidth=2.0, label="obstacle")
    ax.add_patch(c)
    ax.scatter([o[0]], [o[1]], c="tab:orange", s=24)

    x_vals = [a[0], b[0], o[0]]
    y_vals = [a[1], b[1], o[1]]
    pad = 0.08
    ax.set_xlim(min(x_vals) - pad, max(x_vals) + pad)
    ax.set_ylim(min(y_vals) - pad, max(y_vals) + pad)

    ax.set_title(f"Live Scene {scene_id}")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.25)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="best")

    viz["fig"].canvas.draw_idle()
    viz["fig"].canvas.flush_events()


def live_view_add_path(viz, path_xy, pause_sec):
    if viz is None:
        return

    ax = viz["ax"]
    ax.plot(path_xy[:, 0], path_xy[:, 1], color="tab:blue", linewidth=1.2, alpha=0.55)
    viz["fig"].canvas.draw_idle()
    viz["fig"].canvas.flush_events()
    plt.pause(max(0.001, float(pause_sec)))


def close_live_view(viz):
    if viz is None:
        return
    try:
        plt.ioff()
        plt.close(viz["fig"])
    except Exception:
        pass


def save_dataset(save_path, data):
    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    np.savez(
        save_path,
        observations=data["observations"],
        actions=data["actions"],
        next_observations=data["next_observations"],
        terminals=data["terminals"],
        episode_ends=data["episode_ends"],
        episode_ids=data["episode_ids"],
        episode_steps=data["episode_steps"],
        scene_ids=data["scene_ids"],
        profile_ids=data["profile_ids"],
        point_a=data["point_a"],
        point_b=data["point_b"],
        obstacle_params=data["obstacle_params"],
        distance_to_obstacle=data["distance_to_obstacle"],
    )


def main(args):
    if args.max_samples_per_scene < args.min_samples_per_scene:
        raise ValueError("max_samples_per_scene must be >= min_samples_per_scene")
    if args.min_samples_per_scene < 1:
        raise ValueError("min_samples_per_scene must be >= 1")

    rng = np.random.default_rng(args.seed)
    live_viz = init_live_viewer(args.live_viz)

    profiles = ["poly_left", "poly_right", "bezier_left", "bezier_right"]
    profile_to_id = {name: i for i, name in enumerate(profiles)}

    buf = {
        "observations": [],
        "actions": [],
        "next_observations": [],
        "terminals": [],
        "episode_ends": [],
        "episode_ids": [],
        "episode_steps": [],
        "scene_ids": [],
        "profile_ids": [],
        "point_a": [],
        "point_b": [],
        "obstacle_params": [],
        "distance_to_obstacle": [],
    }

    scene_records = []
    total_steps = 0
    ep_id = 0

    for scene_id in range(int(args.num_scenes)):
        a, b = sample_start_end(rng, args)
        o = sample_obstacle_xyz(rng, args, a, b)
        validate_scene_bounds(a, b, o, args)

        live_view_scene_start(live_viz, scene_id, a, b, o, args.obstacle_radius)

        n_traj = int(rng.integers(args.min_samples_per_scene, args.max_samples_per_scene + 1))
        print(f"[scene {scene_id}] A={a.tolist()} B={b.tolist()} obstacle={o.tolist()} n_traj={n_traj}")

        scene_paths = []

        for _ in range(n_traj):
            profile = profiles[int(rng.integers(0, len(profiles)))]
            settings = sample_trajectory_settings(rng, args)

            path = build_path_for_profile(profile, a, b, o, args, settings)
            if min_clearance_3d(path, o, args.obstacle_radius) < args.min_clearance_accept:
                continue
            if final_goal_error(path, b) > float(args.goal_tol):
                continue

            live_view_add_path(live_viz, path[:, :2], args.live_pause)

            tr = path_to_transitions(path, o, args.obstacle_radius)
            if tr is None:
                continue

            n = len(tr["observations"])
            scene_paths.append(path)

            buf["observations"].append(tr["observations"])
            buf["actions"].append(tr["actions"])
            buf["next_observations"].append(tr["next_observations"])
            buf["terminals"].append(tr["terminals"])
            buf["distance_to_obstacle"].append(tr["distance_to_obstacle"])

            buf["episode_ids"].append(np.full((n,), ep_id, dtype=np.int64))
            buf["episode_steps"].append(np.arange(n, dtype=np.int64))
            buf["scene_ids"].append(np.full((n,), scene_id, dtype=np.int64))
            buf["profile_ids"].append(np.full((n,), profile_to_id[profile], dtype=np.int64))
            buf["point_a"].append(np.tile(a[None, :], (n, 1)).astype(np.float32))
            buf["point_b"].append(np.tile(b[None, :], (n, 1)).astype(np.float32))

            obs_param = np.array([o[0], o[1], o[2], args.obstacle_radius], dtype=np.float32)
            buf["obstacle_params"].append(np.tile(obs_param[None, :], (n, 1)).astype(np.float32))

            total_steps += n
            buf["episode_ends"].append(total_steps)
            ep_id += 1

        if len(scene_paths) > 0:
            scene_records.append({
                "scene_id": scene_id,
                "a": a,
                "b": b,
                "obstacle": o,
                "radius": args.obstacle_radius,
                "paths": scene_paths,
            })

    if total_steps == 0:
        raise RuntimeError("No valid synthetic trajectories were generated. Relax constraints.")

    data = {
        "observations": np.concatenate(buf["observations"], axis=0).astype(np.float32),
        "actions": np.concatenate(buf["actions"], axis=0).astype(np.float32),
        "next_observations": np.concatenate(buf["next_observations"], axis=0).astype(np.float32),
        "terminals": np.concatenate(buf["terminals"], axis=0).astype(np.float32),
        "episode_ends": np.asarray(buf["episode_ends"], dtype=np.int64),
        "episode_ids": np.concatenate(buf["episode_ids"], axis=0).astype(np.int64),
        "episode_steps": np.concatenate(buf["episode_steps"], axis=0).astype(np.int64),
        "scene_ids": np.concatenate(buf["scene_ids"], axis=0).astype(np.int64),
        "profile_ids": np.concatenate(buf["profile_ids"], axis=0).astype(np.int64),
        "point_a": np.concatenate(buf["point_a"], axis=0).astype(np.float32),
        "point_b": np.concatenate(buf["point_b"], axis=0).astype(np.float32),
        "obstacle_params": np.concatenate(buf["obstacle_params"], axis=0).astype(np.float32),
        "distance_to_obstacle": np.concatenate(buf["distance_to_obstacle"], axis=0).astype(np.float32),
    }

    save_dataset(args.save_path, data)
    save_scene_visualizations(scene_records, args.viz_dir)
    close_live_view(live_viz)

    print(f"saved dataset: {args.save_path}")
    print(f"saved scene visualizations: {args.viz_dir}")
    print(f"episodes={len(data['episode_ends'])}, samples={len(data['observations'])}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--save_path", type=str, default="data/point_to_point_obstacle_avoid/synthetic_point2point.npz")
    p.add_argument("--viz_dir", type=str, default="data/point_to_point_obstacle_avoid/synthetic_scene_viz")
    p.add_argument("--live_viz", action="store_true")
    p.add_argument("--live_pause", type=float, default=0.03)
    p.add_argument("--seed", type=int, default=0)

    # Scenes and trajectories per scene.
    p.add_argument("--num_scenes", type=int, default=400)
    p.add_argument("--min_samples_per_scene", type=int, default=20)
    p.add_argument("--max_samples_per_scene", type=int, default=40)

    # Start point ranges.
    p.add_argument("--ax_min", type=float, default=0.15)
    p.add_argument("--ax_max", type=float, default=0.20)
    p.add_argument("--ay_min", type=float, default=0.00)
    p.add_argument("--ay_max", type=float, default=0.30)
    p.add_argument("--az_min", type=float, default=0.03)
    p.add_argument("--az_max", type=float, default=0.07)

    # End point ranges.
    p.add_argument("--bx_min", type=float, default=0.50)
    p.add_argument("--bx_max", type=float, default=0.58)
    p.add_argument("--by_min", type=float, default=0.00)
    p.add_argument("--by_max", type=float, default=0.30)
    p.add_argument("--bz_min", type=float, default=0.03)
    p.add_argument("--bz_max", type=float, default=0.07)
    p.add_argument("--min_start_end_distance", type=float, default=0.35)

    # Obstacle ranges.
    p.add_argument("--ox_min", type=float, default=0.25)
    p.add_argument("--ox_max", type=float, default=0.58)
    p.add_argument("--oy_min", type=float, default=0.00)
    p.add_argument("--oy_max", type=float, default=0.30)
    p.add_argument("--oz_min", type=float, default=0.03)
    p.add_argument("--oz_max", type=float, default=0.07)
    p.add_argument("--obstacle_radius", type=float, default=0.06)
    p.add_argument("--obstacle_endpoint_clearance", type=float, default=0.08)

    # Require obstacle overlap with shortest path A->B.
    p.add_argument("--path_overlap_tolerance", type=float, default=0.0)

    # Trajectory shaping settings.
    p.add_argument("--rate", type=float, default=60.0)
    p.add_argument("--fixed_traj_len", type=int, default=240)
    p.add_argument("--margin", type=float, default=0.06)
    p.add_argument("--min_clearance_accept", type=float, default=0.01)
    p.add_argument("--goal_tol", type=float, default=0.01)

    p.add_argument("--poly_influence_width_min", type=float, default=0.20)
    p.add_argument("--poly_influence_width_max", type=float, default=0.45)
    p.add_argument("--poly_max_amp_scale_min", type=float, default=2.0)
    p.add_argument("--poly_max_amp_scale_max", type=float, default=4.5)
    p.add_argument("--tangent_gain_min", type=float, default=0.15)
    p.add_argument("--tangent_gain_max", type=float, default=0.40)

    main(p.parse_args())
