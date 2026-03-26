#!/usr/bin/env python3
"""
Validate published end-effector state consistency.

Checks performed:
1) Quaternion normalization for /robot_ee_pose.
2) Linear velocity consistency:
   finite-difference(position) vs published linear velocity.
3) Angular velocity consistency:
   finite-difference(quaternion) vs published angular velocity.

This script does NOT need robot model imports; it checks internal consistency
of published topics in real time.
"""

import argparse
from collections import deque

import numpy as np
import rospy
from std_msgs.msg import Float64MultiArray


def quat_normalize(q):
    n = np.linalg.norm(q)
    if n < 1e-12:
        return q
    return q / n


def quat_conjugate(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=np.float64)


def quat_multiply(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)


def angular_velocity_from_quat(q_prev, q_curr, dt):
    """
    Approximate angular velocity in world frame using quaternion delta.
    Returns 3D omega vector.
    """
    if dt <= 1e-9:
        return np.zeros(3, dtype=np.float64)

    q_prev = quat_normalize(q_prev)
    q_curr = quat_normalize(q_curr)

    dq = quat_multiply(q_curr, quat_conjugate(q_prev))
    dq = quat_normalize(dq)

    # Enforce shortest-arc quaternion
    if dq[3] < 0.0:
        dq = -dq

    w = np.clip(dq[3], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(1.0 - w * w, 0.0))

    if s < 1e-8:
        axis = np.zeros(3, dtype=np.float64)
    else:
        axis = dq[:3] / s

    return axis * (angle / dt)


class EEConsistencyChecker:
    def __init__(self, pose_topic, vel_topic, min_dt, print_every, warn_quat_tol):
        self.pose_topic = pose_topic
        self.vel_topic = vel_topic
        self.min_dt = min_dt
        self.print_every = print_every
        self.warn_quat_tol = warn_quat_tol

        self.last_pose_t = None
        self.last_pos = None
        self.last_quat = None

        self.latest_vel = None
        self.latest_vel_t = None

        self.count = 0
        self.err_lin_hist = deque(maxlen=200)
        self.err_ang_hist = deque(maxlen=200)

        self.sub_pose = rospy.Subscriber(self.pose_topic, Float64MultiArray, self.pose_cb, queue_size=50)
        self.sub_vel = rospy.Subscriber(self.vel_topic, Float64MultiArray, self.vel_cb, queue_size=50)

    def vel_cb(self, msg):
        arr = np.asarray(msg.data, dtype=np.float64)
        if arr.size < 6:
            return
        self.latest_vel = arr[:6]
        self.latest_vel_t = rospy.Time.now().to_sec()

    def pose_cb(self, msg):
        arr = np.asarray(msg.data, dtype=np.float64)
        if arr.size < 7:
            return

        t = rospy.Time.now().to_sec()
        pos = arr[:3]
        quat = arr[3:7]

        qn = np.linalg.norm(quat)
        quat_norm_err = abs(qn - 1.0)
        if quat_norm_err > self.warn_quat_tol:
            rospy.logwarn_throttle(
                1.0,
                "[ee-check] Quaternion norm error high: |norm-1|=%.3e (norm=%.6f)",
                quat_norm_err,
                qn,
            )

        if self.last_pose_t is None:
            self.last_pose_t = t
            self.last_pos = pos.copy()
            self.last_quat = quat.copy()
            return

        dt = t - self.last_pose_t
        if dt < self.min_dt:
            return

        v_lin_fd = (pos - self.last_pos) / dt
        v_ang_fd = angular_velocity_from_quat(self.last_quat, quat, dt)

        self.last_pose_t = t
        self.last_pos = pos.copy()
        self.last_quat = quat.copy()

        if self.latest_vel is None:
            return

        v_lin_pub = self.latest_vel[:3]
        v_ang_pub = self.latest_vel[3:6]

        err_lin = float(np.linalg.norm(v_lin_fd - v_lin_pub))
        err_ang = float(np.linalg.norm(v_ang_fd - v_ang_pub))

        self.err_lin_hist.append(err_lin)
        self.err_ang_hist.append(err_ang)

        self.count += 1
        if self.count % self.print_every == 0:
            lin_mean = float(np.mean(self.err_lin_hist)) if self.err_lin_hist else np.nan
            lin_max = float(np.max(self.err_lin_hist)) if self.err_lin_hist else np.nan
            ang_mean = float(np.mean(self.err_ang_hist)) if self.err_ang_hist else np.nan
            ang_max = float(np.max(self.err_ang_hist)) if self.err_ang_hist else np.nan

            print("\n[ee-check] samples=", self.count)
            print("  quat_norm_err      = {:.3e}".format(quat_norm_err))
            print("  lin_err_now        = {:.6f}".format(err_lin))
            print("  lin_err_mean/max   = {:.6f} / {:.6f}".format(lin_mean, lin_max))
            print("  ang_err_now        = {:.6f}".format(err_ang))
            print("  ang_err_mean/max   = {:.6f} / {:.6f}".format(ang_mean, ang_max))
            print("  v_lin_fd           =", np.round(v_lin_fd, 5).tolist())
            print("  v_lin_pub          =", np.round(v_lin_pub, 5).tolist())
            print("  v_ang_fd           =", np.round(v_ang_fd, 5).tolist())
            print("  v_ang_pub          =", np.round(v_ang_pub, 5).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose_topic", type=str, default="/gen3_2f/robot_ee_pose")
    parser.add_argument("--vel_topic", type=str, default="/gen3_2f/robot_ee_velocity")
    parser.add_argument("--min_dt", type=float, default=1e-3, help="Minimum dt for FD checks")
    parser.add_argument("--print_every", type=int, default=20)
    parser.add_argument("--warn_quat_tol", type=float, default=1e-3)
    args = parser.parse_args(rospy.myargv()[1:])

    rospy.init_node("check_ee_publish_consistency", anonymous=True)
    EEConsistencyChecker(
        pose_topic=args.pose_topic,
        vel_topic=args.vel_topic,
        min_dt=args.min_dt,
        print_every=args.print_every,
        warn_quat_tol=args.warn_quat_tol,
    )
    rospy.loginfo("[ee-check] Listening pose=%s vel=%s", args.pose_topic, args.vel_topic)
    rospy.spin()


if __name__ == "__main__":
    main()
