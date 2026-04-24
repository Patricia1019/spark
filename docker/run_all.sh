#!/usr/bin/env bash
set -euo pipefail

ROS_SETUP="source /opt/ros/noetic/setup.bash"
if [[ -n "${MOVEIT_WS:-}" && -f "${MOVEIT_WS}/devel/setup.bash" ]]; then
  ROS_SETUP="${ROS_SETUP} && source ${MOVEIT_WS}/devel/setup.bash"
fi

ROS_PYTHONPATH="/opt/ros/noetic/lib/python3/dist-packages"
export ROS_MASTER_URI="${ROS_MASTER_URI:-http://127.0.0.1:11311}"
export ROS_IP="${ROS_IP:-127.0.0.1}"

export PYTHONPATH="/workspace/CleanDiffuser/spark/module/spark_agent:/workspace/CleanDiffuser/spark/module/spark_policy:/workspace/CleanDiffuser/spark/module/spark_robot:/workspace/CleanDiffuser/spark/module/spark_task:/workspace/CleanDiffuser/spark/module/spark_utils:/workspace/CleanDiffuser/spark/pipeline:/workspace/CleanDiffuser/spark/wrapper/spark_algo:/workspace/CleanDiffuser/spark/wrapper/spark_env:${PYTHONPATH:-}"

SPARK_ENABLE_VIEWER="${SPARK_ENABLE_VIEWER:-0}"
export SPARK_ENABLE_VIEWER
SKIP_SPARK="${SKIP_SPARK:-0}"

cleanup() {
  set +e
  if [[ -n "${PLANNER_PID:-}" ]]; then kill "${PLANNER_PID}" 2>/dev/null || true; fi
  if [[ -n "${MOVEIT_PID:-}" ]]; then kill "${MOVEIT_PID}" 2>/dev/null || true; fi
  if [[ -n "${SPARK_PID:-}" ]]; then kill "${SPARK_PID}" 2>/dev/null || true; fi
  if [[ -n "${ROSCORE_PID:-}" ]]; then kill "${ROSCORE_PID}" 2>/dev/null || true; fi
}
trap cleanup EXIT INT TERM

echo "[run_all] starting roscore"
bash -lc "${ROS_SETUP} && roscore" >/tmp/roscore.log 2>&1 &
ROSCORE_PID=$!
sleep 2

echo "[run_all] starting Spark teleop (viewer=${SPARK_ENABLE_VIEWER})"
if [[ "${SKIP_SPARK}" == "1" ]]; then
  echo "[run_all] SKIP_SPARK=1, not starting Spark teleop inside container"
else
  PYTHONPATH="${ROS_PYTHONPATH}:${PYTHONPATH}" \
  ROS_MASTER_URI="${ROS_MASTER_URI}" \
  ROS_IP="${ROS_IP}" \
  python3 /workspace/CleanDiffuser/spark/example/gen3/run_gen3_teleop_sim.py >/tmp/spark_teleop.log 2>&1 &
  SPARK_PID=$!
  sleep 3
fi

if [[ -n "${MOVEIT_PACKAGE:-}" ]]; then
  MOVEIT_LAUNCH="${MOVEIT_LAUNCH:-demo.launch}"
  echo "[run_all] launching MoveIt: ${MOVEIT_PACKAGE} ${MOVEIT_LAUNCH}"
  bash -lc "${ROS_SETUP} && roslaunch ${MOVEIT_PACKAGE} ${MOVEIT_LAUNCH}" >/tmp/moveit.log 2>&1 &
  MOVEIT_PID=$!
  sleep 4
else
  echo "[run_all] MOVEIT_PACKAGE is not set; skipping MoveIt launch"
fi

if [[ "${RUN_PLANNER:-0}" == "1" ]]; then
  GROUP="${GROUP:-arm}"
  JOINT_TARGET="${JOINT_TARGET:-0.0 0.35 0.0 -1.2 0.0 1.0 0.0}"
  echo "[run_all] running planner bridge -> /gen3_2f/joint_target"
  # shellcheck disable=SC2086
  bash -lc "${ROS_SETUP} && python3 /workspace/CleanDiffuser/spark/example/gen3/plan_moveit_joint_traj_to_spark.py --group ${GROUP} --joint-target ${JOINT_TARGET}" &
  PLANNER_PID=$!
fi

echo "[run_all] services up. logs: /tmp/roscore.log /tmp/spark_teleop.log /tmp/moveit.log"
wait -n
