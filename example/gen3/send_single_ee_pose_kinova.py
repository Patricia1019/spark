#!/usr/bin/env python3
"""
Send one Kinova Gen3 Cartesian EE target (x, y, z) while keeping the tool pointing down.

Default orientation is a down-facing quaternion:
    q = [0.70710678, 0.70710678, 0.0, 0.0]

Usage example:
    python3 send_single_ee_pose_kinova.py --x 0.32 --y 0.12 --z 0.18
"""

import argparse
import math
import threading
import time

import rospy
from geometry_msgs.msg import PoseStamped


latest_feedback = None
feedback_lock = threading.Lock()


def feedback_cb(msg: PoseStamped):
    global latest_feedback
    with feedback_lock:
        latest_feedback = msg


def quat_norm(qx: float, qy: float, qz: float, qw: float):
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n < 1e-12:
        raise ValueError("Quaternion norm is zero.")
    return qx / n, qy / n, qz / n, qw / n


def reached_xyz(target_xyz, tol):
    with feedback_lock:
        msg = latest_feedback

    if msg is None:
        return False

    dx = msg.pose.position.x - target_xyz[0]
    dy = msg.pose.position.y - target_xyz[1]
    dz = msg.pose.position.z - target_xyz[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    return dist <= tol


def main():
    parser = argparse.ArgumentParser(description="Send one EE xyz pose to Kinova with downward orientation.")
    parser.add_argument("--x", type=float, required=True, help="Target x in base frame (m)")
    parser.add_argument("--y", type=float, required=True, help="Target y in base frame (m)")
    parser.add_argument("--z", type=float, required=True, help="Target z in base frame (m)")

    parser.add_argument("--qx", type=float, default=0.70710678, help="Quaternion x (default: down-facing)")
    parser.add_argument("--qy", type=float, default=0.70710678, help="Quaternion y (default: down-facing)")
    parser.add_argument("--qz", type=float, default=0.0, help="Quaternion z")
    parser.add_argument("--qw", type=float, default=0.0, help="Quaternion w")

    parser.add_argument("--target_topic", default="/kinova_ros_control/cartesian_target")
    parser.add_argument("--feedback_topic", default="/kinova_ros_control/feedback_cartesian_fk")
    parser.add_argument("--frame_id", default="base_link")
    parser.add_argument("--rate", type=float, default=20.0, help="Publish rate while commanding")
    parser.add_argument("--publish_for", type=float, default=2.0, help="Seconds to repeatedly publish target")
    parser.add_argument("--wait", action="store_true", help="Wait until XYZ is reached")
    parser.add_argument("--timeout", type=float, default=10.0, help="Timeout when --wait is used")
    parser.add_argument("--pos_tol", type=float, default=0.005, help="Position tolerance in meters")
    args = parser.parse_args()

    qx, qy, qz, qw = quat_norm(args.qx, args.qy, args.qz, args.qw)
    target_xyz = (args.x, args.y, args.z)

    rospy.init_node("send_single_ee_pose_kinova", anonymous=True)

    rospy.Subscriber(args.feedback_topic, PoseStamped, feedback_cb, queue_size=1)
    pub = rospy.Publisher(args.target_topic, PoseStamped, queue_size=10)

    rospy.sleep(0.5)

    msg = PoseStamped()
    msg.header.frame_id = args.frame_id
    msg.pose.position.x = target_xyz[0]
    msg.pose.position.y = target_xyz[1]
    msg.pose.position.z = target_xyz[2]
    msg.pose.orientation.x = qx
    msg.pose.orientation.y = qy
    msg.pose.orientation.z = qz
    msg.pose.orientation.w = qw

    rospy.loginfo(
        "Sending EE target xyz=(%.4f, %.4f, %.4f), q=(%.4f, %.4f, %.4f, %.4f)",
        target_xyz[0],
        target_xyz[1],
        target_xyz[2],
        qx,
        qy,
        qz,
        qw,
    )

    rate = rospy.Rate(args.rate)
    t0 = time.time()
    while not rospy.is_shutdown() and (time.time() - t0) < args.publish_for:
        msg.header.stamp = rospy.Time.now()
        pub.publish(msg)
        rate.sleep()

    if args.wait:
        rospy.loginfo("Waiting to reach target (tol=%.4f m, timeout=%.1f s)", args.pos_tol, args.timeout)
        t1 = time.time()
        while not rospy.is_shutdown() and (time.time() - t1) < args.timeout:
            msg.header.stamp = rospy.Time.now()
            pub.publish(msg)
            if reached_xyz(target_xyz, args.pos_tol):
                rospy.loginfo("Target reached.")
                return
            rate.sleep()
        rospy.logwarn("Timeout: target not reached within %.1f s.", args.timeout)


if __name__ == "__main__":
    main()
