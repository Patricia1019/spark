#!/usr/bin/env bash
set -euo pipefail

WS_DIR="/home/patricia/data/moveit_ws"
URDF_SRC="/home/patricia/Desktop/Learn/projects/diffusion-koopman/CleanDiffuser/spark/module/spark_robot/resources/gen3/gen3.urdf"
URDF_FIXED_DIR="${WS_DIR}/gen3_moveit_urdf"
URDF_FIXED="${URDF_FIXED_DIR}/gen3_moveit.urdf"

mkdir -p "${WS_DIR}/src"
echo "Created workspace: ${WS_DIR}"

if [[ -z "${DISPLAY:-}" ]]; then
  echo "DISPLAY is not set. Please run this from a graphical terminal session."
  exit 1
fi

if ! command -v xhost >/dev/null 2>&1; then
  echo "xhost command not found. Install x11-xserver-utils and retry."
  exit 1
fi

# Allow container root user to access the host X server for Setup Assistant GUI.
xhost +local:root >/dev/null
cleanup() {
  xhost -local:root >/dev/null 2>&1 || true
}
trap cleanup EXIT

mkdir -p "${URDF_FIXED_DIR}"
if [[ ! -f "${URDF_SRC}" ]]; then
  echo "URDF not found: ${URDF_SRC}"
  exit 1
fi

# MoveIt Setup Assistant cannot resolve './meshes/...' URIs reliably in Docker.
# Create a temporary URDF that uses absolute file:// mesh paths.
sed 's|filename="\./meshes/|filename="file:///workspace/CleanDiffuser/spark/module/spark_robot/resources/gen3/meshes/gen3/|g' \
  "${URDF_SRC}" > "${URDF_FIXED}"

echo "Generated MoveIt-friendly URDF: ${URDF_FIXED}"

echo "Launching MoveIt Setup Assistant in Docker..."
echo "In the GUI:"
echo "1) Create New MoveIt Configuration Package"
echo "2) Load URDF: /moveit_ws/gen3_moveit_urdf/gen3_moveit.urdf"
echo "3) Save package to: /moveit_ws/src/gen3_2f85_moveit_config"

docker run --rm -it --network host \
  -e DISPLAY="${DISPLAY}" \
  -e QT_X11_NO_MITSHM=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /home/patricia/Desktop/Learn/projects/diffusion-koopman:/workspace \
  -v "${WS_DIR}":/moveit_ws \
  --entrypoint bash spark-moveit:latest -lc \
  "source /opt/ros/noetic/setup.bash && roslaunch moveit_setup_assistant setup_assistant.launch"

echo "Building workspace..."
docker run --rm -it --network host \
  -v "${WS_DIR}":/moveit_ws \
  --entrypoint bash spark-moveit:latest -lc \
  "source /opt/ros/noetic/setup.bash && cd /moveit_ws && catkin_make"

echo "Done. Workspace is ready at ${WS_DIR}."
