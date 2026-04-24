# MoveIt + Spark One-Container Run

This Docker setup starts:
- ROS master (`roscore`)
- Spark Gen3 teleop sim (headless by default)
- MoveIt launch file (if provided)
- Optional planner bridge to publish `/gen3_2f/joint_target`

Important in this environment:
- Running Spark inside this Noetic container is not reliable due to Python/pinocchio-casadi compatibility.
- Use the split setup below: MoveIt in Docker, Spark teleop on host.

## Build

From repository root:

```bash
docker build --no-cache -f CleanDiffuser/spark/docker/Dockerfile.moveit-spark -t spark-moveit:latest .
```

## Recommended: Split Setup (Works)

### Terminal A: MoveIt + ROS master in Docker

Use this MoveIt catkin workspace path:
- `/home/patricia/data/moveit_ws`

It should contain:
- `devel/setup.bash`
- your package (for example `gen3_2f85_moveit_config`)

When generating the MoveIt package with Setup Assistant, use:
- `/moveit_ws/gen3_moveit_urdf/gen3_moveit.urdf`

```bash
docker run --rm -it --network host \
  -v /home/patricia/data/moveit_ws:/moveit_ws \
  -e MOVEIT_WS=/moveit_ws \
  -e MOVEIT_PACKAGE=gen3_2f85_moveit_config \
  -e MOVEIT_LAUNCH=demo.launch \
  -e SKIP_SPARK=1 \
  spark-moveit:latest
```

Keep this terminal open.

### Terminal B: Spark teleop on host

```bash
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=127.0.0.1
cd /home/patricia/Desktop/Learn/projects/diffusion-koopman/CleanDiffuser/spark
python example/gen3/run_gen3_teleop_sim.py
```

### Terminal C: Verify topics

```bash
source /opt/ros/noetic/setup.bash
export ROS_MASTER_URI=http://127.0.0.1:11311
export ROS_IP=127.0.0.1
rostopic list | grep gen3_2f
```

Expected topics include:
- `/gen3_2f/joint_target`
- `/gen3_2f/robot_state`
- `/gen3_2f/robot_ee_pose`

### Terminal D: Publish one planned joint trajectory

```bash
docker run --rm -it --network host \
  -v /home/patricia/data/moveit_ws:/moveit_ws \
  --entrypoint bash \
  spark-moveit:latest -lc \
  "source /opt/ros/noetic/setup.bash && source /moveit_ws/devel/setup.bash && \
   python3 /workspace/CleanDiffuser/spark/example/gen3/plan_moveit_joint_traj_to_spark.py \
   --group arm --joint-target 0.0 0.35 0.0 -1.2 0.0 1.0 0.0"
```

### Confirm command publishing

```bash
rostopic echo -n 1 /gen3_2f/joint_target
```

## Optional: Run All In Container (May Fail Here)

Set `MOVEIT_PACKAGE` to your generated/installed Gen3 MoveIt config package.

```bash
docker run --rm -it --network host \
  -e MOVEIT_PACKAGE=gen3_2f85_moveit_config \
  -e MOVEIT_LAUNCH=demo.launch \
  spark-moveit:latest
```

## Optional: Services + Planner In Container (May Fail Here)

```bash
docker run --rm -it --network host \
  -e MOVEIT_PACKAGE=gen3_2f85_moveit_config \
  -e MOVEIT_LAUNCH=demo.launch \
  -e RUN_PLANNER=1 \
  -e GROUP=arm \
  -e JOINT_TARGET="0.0 0.35 0.0 -1.2 0.0 1.0 0.0" \
  spark-moveit:latest
```

## Notes

- If your MoveIt config workspace is external, mount and source it:

```bash
docker run --rm -it --network host \
  -v /home/patricia/data/moveit_ws:/moveit_ws \
  -e MOVEIT_WS=/moveit_ws \
  -e MOVEIT_PACKAGE=gen3_2f85_moveit_config \
  spark-moveit:latest
```

- Logs inside container:
  - `/tmp/roscore.log`
  - `/tmp/spark_teleop.log`
  - `/tmp/moveit.log`

- The image imports Spark modules via `PYTHONPATH` at runtime (no editable pip install during build).

## Troubleshooting

- `ERROR: Unable to communicate with master!`
  The container likely exited. Check container logs and keep Terminal A running.

- `RLException ... package [gen3_2f85_moveit_config]`
  Your MoveIt package is not in container ROS path. Mount workspace and set `MOVEIT_WS`.

- `Error retrieving file [./meshes/...]: Could not resolve host: .`
  Use the generated URDF `/moveit_ws/gen3_moveit_urdf/gen3_moveit.urdf` instead of the raw source URDF.

- No `/gen3_2f/*` topics
  Ensure Terminal A (Docker) and Terminal B (Spark host) are both running with the same `ROS_MASTER_URI`.
