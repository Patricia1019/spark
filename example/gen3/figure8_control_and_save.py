#!/usr/bin/env python3
import os
import argparse
import numpy as np
import rospy
from std_msgs.msg import Float64MultiArray


EE_TOPIC = "/gen3_2f/robot_ee_pose"
TARGET_TOPIC = "/gen3_2f/robot_target"

ee_msg = None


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


def parse_ee_position(msg):
    arr = np.asarray(msg.data, dtype=np.float32)
    if arr.shape[0] < 3:
        raise ValueError(f"robot_ee_pose has {arr.shape[0]} values, expected at least 3")
    return arr[:3].copy()


def figure8_transform(t, center, ry, rz, signed_speed, phase=0.0):
    """
    Deterministic figure-8 in yz plane, x fixed.

    Condition:
        [cx, cy, cz, ry, rz, signed_speed]
    """
    cx, cy, cz = center
    s = signed_speed * t + phase

    x = cx
    y = cy + ry * np.cos(s) / (1.0 + np.sin(s) ** 2)
    z = cz + 2.0 * rz * np.sin(s) * np.cos(s) / (1.0 + np.sin(s) ** 2)

    R = np.eye(3, dtype=np.float32)
    return make_transform(x, y, z, R=R)


def limit_position_step(prev_xyz_cmd, target_xyz, max_step):
    delta = target_xyz - prev_xyz_cmd
    dist = np.linalg.norm(delta)
    if dist > max_step and dist > 1e-12:
        delta = delta / dist * max_step
    return prev_xyz_cmd + delta


def sample_episode_params(args, rng):
    direction = 1.0
    if args.randomize_direction:
        direction = rng.choice([-1.0, 1.0])
    elif args.signed_speed < 0:
        direction = -1.0

    if args.randomize:
        speed_mag = rng.uniform(args.speed_min, args.speed_max)
        ry = rng.uniform(args.ry_min, args.ry_max)
        rz = rng.uniform(args.rz_min, args.rz_max)

        # Enforce fixed trajectory start pose at t=0, phase=0:
        # x_start = cx
        # y_start = cy + ry
        # z_start = cz + 0?  No. With this parameterization at phase=0, z_start = cz
        # If you want fixed z start, cz should equal start_z.
        cx = args.start_x
        cy = args.start_y - ry
        cz = args.start_z - rz

        return {
            "cx": cx,
            "cy": cy,
            "cz": cz,
            "ry": ry,
            "rz": rz,
            "signed_speed": direction * speed_mag,
        }

    return {
        "cx": args.cx,
        "cy": args.cy,
        "cz": args.cz,
        "ry": args.ry,
        "rz": args.rz,
        "signed_speed": args.signed_speed,
    }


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
    )

    print(f"\nSaved dataset to: {save_path}")
    print(f"observations:      {np.asarray(observations).shape}")
    print(f"actions:           {np.asarray(actions).shape}")
    print(f"next_observations: {np.asarray(next_observations).shape}")
    print(f"episode_ends:      {np.asarray(episode_ends).shape}")
    print(f"figure8_params:    {np.asarray(figure8_params).shape}")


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
    ]
    for k in required:
        if k not in d:
            raise RuntimeError(f"resume_npz missing key: {k}")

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
    }, 0


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--save_path",
        type=str,
        default="/home/patricia/Desktop/Learn/projects/diffusion-koopman/spark/data/figure8/kinova_gen3_figure8_fixedstart_pos_delta.npz",
    )
    parser.add_argument("--resume_npz", type=str, default=None)
    parser.add_argument("--save_every", type=int, default=50)

    parser.add_argument("--hz", type=float, default=50.0)
    parser.add_argument("--num_episodes", type=int, default=503)
    parser.add_argument("--steps_per_episode", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)

    # Fixed robot reset pose in world frame
    parser.add_argument("--reset_x", type=float, default=0.45)
    parser.add_argument("--reset_y", type=float, default=0.00)
    parser.add_argument("--reset_z", type=float, default=0.40)

    # Fixed trajectory start pose in world frame
    parser.add_argument("--start_x", type=float, default=0.45)
    parser.add_argument("--start_y", type=float, default=0.20)
    parser.add_argument("--start_z", type=float, default=0.50)

    parser.add_argument("--phase", type=float, default=0.0)

    parser.add_argument("--randomize", action="store_true")
    parser.add_argument("--randomize_direction", action="store_true")

    # Non-randomized defaults
    parser.add_argument("--cx", type=float, default=0.45)
    parser.add_argument("--cy", type=float, default=-0.10)
    parser.add_argument("--cz", type=float, default=0.50)
    parser.add_argument("--ry", type=float, default=0.30)
    parser.add_argument("--rz", type=float, default=0.25)
    parser.add_argument("--signed_speed", type=float, default=0.8)

    # Randomization ranges
    parser.add_argument("--ry_min", type=float, default=0.10)
    parser.add_argument("--ry_max", type=float, default=0.30)
    parser.add_argument("--rz_min", type=float, default=0.05)
    parser.add_argument("--rz_max", type=float, default=0.20)
    parser.add_argument("--speed_min", type=float, default=0.4)
    parser.add_argument("--speed_max", type=float, default=0.8)

    parser.add_argument("--max_pos_step", type=float, default=0.01)

    parser.add_argument("--settle_timeout", type=float, default=8.0)
    parser.add_argument("--settle_stable_steps", type=int, default=10)
    parser.add_argument("--settle_pos_tol", type=float, default=0.008)
    parser.add_argument("--settle_lin_vel_tol", type=float, default=0.02)

    args, _ = parser.parse_known_args()
    rng = np.random.default_rng(args.seed)

    rospy.init_node("gen3_figure8_collect_fixedstart_pos_delta")
    rospy.Subscriber(EE_TOPIC, Float64MultiArray, ee_cb, queue_size=100)
    pub = rospy.Publisher(TARGET_TOPIC, Float64MultiArray, queue_size=10)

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

    try:
        for ep in range(start_episode, args.num_episodes):
            if rospy.is_shutdown():
                break

            p = sample_episode_params(args, rng)
            center = (p["cx"], p["cy"], p["cz"])

            print(
                f"[episode {ep+1}/{args.num_episodes}] "
                f"cx={p['cx']:.3f}, cy={p['cy']:.3f}, cz={p['cz']:.3f}, "
                f"ry={p['ry']:.3f}, rz={p['rz']:.3f}, "
                f"signed_speed={p['signed_speed']:.3f}"
            )

            reset_ok = wait_for_settle(pub, rate, fixed_reset_T, args)
            if not reset_ok:
                print(f"Episode {ep}: fixed-reset settle timeout; continue anyway.")

            traj_start_T = figure8_transform(
                t=0.0,
                center=center,
                ry=p["ry"],
                rz=p["rz"],
                signed_speed=p["signed_speed"],
                phase=args.phase,
            )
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

                T_target = figure8_transform(
                    t=t,
                    center=center,
                    ry=p["ry"],
                    rz=p["rz"],
                    signed_speed=p["signed_speed"],
                    phase=args.phase,
                )

                xyz = T_target[:3, 3].copy()
                if prev_xyz_cmd is None:
                    prev_xyz_cmd = xyz.copy()
                xyz_limited = limit_position_step(prev_xyz_cmd, xyz, max_step=args.max_pos_step)
                T_target[:3, 3] = xyz_limited
                prev_xyz_cmd = xyz_limited.copy()

                publish_target(pub, T_target)

                if ee_msg is None:
                    rate.sleep()
                    t += dt_nominal
                    continue

                next_pos = parse_ee_position(ee_msg)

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

                    is_last = (step == args.steps_per_episode)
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

                    curr_pos = next_pos.copy()
                    curr_time = now
                    curr_step = step

                t += dt_nominal
                rate.sleep()

            episode_ends.append(len(observations))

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
                    ep + 1,
                )

    except KeyboardInterrupt:
        print("\nKeyboardInterrupt received. Saving current progress...")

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
    )


if __name__ == "__main__":
    main()