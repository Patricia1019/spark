import argparse
import os
import signal
import sys

SPARK_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOCAL_PACKAGE_PATHS = [
    "pipeline",
    "module/spark_agent",
    "module/spark_task",
    "module/spark_policy",
    "module/spark_robot",
    "module/spark_utils",
    "wrapper/spark_algo",
    "wrapper/spark_env",
]
for rel_path in reversed(LOCAL_PACKAGE_PATHS):
    package_path = os.path.join(SPARK_ROOT, rel_path)
    if package_path in sys.path:
        sys.path.remove(package_path)
    sys.path.insert(0, package_path)

from spark_pipeline import TeleopPipeline as Pipeline
from spark_pipeline import Gen32fTeleopPipelineConfig as PipelineConfig
import spark_pipeline

USE_ROS = True
_ACTIVE_PIPELINE = None
_INTERRUPT_COUNT = 0


def _env_flag(name, default=False):
    value = os.getenv(name)
    if value is None:
        return bool(default)
    return value.strip().lower() in {"1", "true", "yes", "on"}

def config_task_module(cfg: PipelineConfig, **kwargs):
    """Configure task-related settings."""
    cfg.env.task.enable_ros = USE_ROS # enable only when an external ROS teleop source is available
    cfg.env.task.ros_params = dict(
        robot_command_topic = "/gen3_2f/robot_command",
        robot_state_topic   = "/gen3_2f/robot_state",
        robot_joint_vel_topic = "/gen3_2f/robot_joint_velocity",
        robot_joint_target_topic = "/gen3_2f/joint_target",
        robot_ee_pose_topic = "/gen3_2f/robot_ee_pose",
        robot_ee_vel_topic = "/gen3_2f/robot_ee_velocity",
        robot_teleop_topic  = "/gen3_2f/robot_target",
        obstacle_topic      = "/gen3_2f/human_state",
        cart_traj_topic     = "/gen3_2f/cartesian_trajectory",
        agent_pos_topic     = "/gen3_2f/agent_position",
    )
    cfg.env.task.mode = "Velocity"
    # Consume at least one obstacle from obstacle_topic so externally published obstacles are visualized.
    cfg.env.task.num_obstacle_task = 1
    if "Single" not in cfg.robot.cfg.class_name:
        cfg.env.task.use_dual_arm = True
        cfg.env.task.goal_left_init = [0.4, 0.3, 0.5]
        cfg.env.task.goal_right_init = [0.4, -0.3, 0.5]
    return cfg

def config_agent_module(cfg: PipelineConfig, **kwargs):
    """Configure agent-related settings."""
    cfg.env.agent.class_name = kwargs.get("agent_cfg")
    cfg.env.agent.obstacle_debug["manual_movement_step_size"] = 0.2 # Tune step size for keyboard controlled obstacles
    # Spawn one manual/debug obstacle at startup and control it from keyboard.
    cfg.env.agent.obstacle_debug["num_obstacle"] = 1
    cfg.env.agent.use_sim_dynamics = False
    viewer_env = os.getenv("SPARK_ENABLE_VIEWER", "1").strip().lower()
    env_enable_viewer = viewer_env not in {"0", "false", "no"}
    cfg.env.agent.enable_viewer = kwargs.get("enable_viewer", env_enable_viewer)
    cfg.env.agent.save_video = kwargs.get("save_video", _env_flag("SPARK_SAVE_VIDEO", False))
    cfg.env.agent.video_path = kwargs.get("video_path", os.getenv("SPARK_VIDEO_PATH", ""))
    cfg.env.agent.video_fps = kwargs.get("video_fps", float(os.getenv("SPARK_VIDEO_FPS", "20.0")))
    cfg.env.agent.video_stride = kwargs.get("video_stride", int(os.getenv("SPARK_VIDEO_STRIDE", "5")))
    cfg.env.agent.video_max_frames = kwargs.get("video_max_frames", int(os.getenv("SPARK_VIDEO_MAX_FRAMES", "2000")))
    cfg.env.agent.video_status_interval = kwargs.get("video_status_interval", int(os.getenv("SPARK_VIDEO_STATUS_INTERVAL", "50")))
    cfg.env.agent.video_alpha_scale = kwargs.get("video_alpha_scale", float(os.getenv("SPARK_VIDEO_ALPHA_SCALE", "0.35")))
    cfg.env.agent.video_width = kwargs.get("video_width", int(os.getenv("SPARK_VIDEO_WIDTH", "1280")))
    cfg.env.agent.video_height = kwargs.get("video_height", int(os.getenv("SPARK_VIDEO_HEIGHT", "720")))
    return cfg

def config_policy_module(cfg: PipelineConfig, **kwargs):
    """Configure policy-related settings."""
    # Use the default policy configuration
    return cfg

def config_safety_module(cfg: PipelineConfig, **kwargs):
    """Configure safety-related settings."""
    # --------------------- Config Safe Control Algorithm --------------------- #
    safe_algo = kwargs.get("safe_algo", "bypass")  # Default to 'bypass' if not provided
    if safe_algo == "bypass":
        cfg.algo.safe_controller.safe_algo.class_name = "ByPassSafeControl"
    elif safe_algo == "ssa":
        cfg.algo.safe_controller.safe_algo.class_name = "BasicSafeSetAlgorithm"
        cfg.algo.safe_controller.safe_algo.eta_ssa = 0.1
        cfg.algo.safe_controller.safe_algo.control_weight = [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
        ]
    elif safe_algo == "rssa":
        cfg.algo.safe_controller.safe_algo.class_name = "RelaxedSafeSetAlgorithm"
        cfg.algo.safe_controller.safe_algo.eta_ssa = 0.1
        cfg.algo.safe_controller.safe_algo.slack_weight = 1e3
        cfg.algo.safe_controller.safe_algo.control_weight = [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
        ]
    elif safe_algo == "sss":
        cfg.algo.safe_controller.safe_algo.class_name = "BasicSublevelSafeSetAlgorithm"
        cfg.algo.safe_controller.safe_algo.lambda_sss = 10.0
        cfg.algo.safe_controller.safe_algo.control_weight = [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
        ]
    elif safe_algo == "rsss":
        cfg.algo.safe_controller.safe_algo.class_name = "RelaxedSublevelSafeSetAlgorithm"
        cfg.algo.safe_controller.safe_algo.lambda_sss = 10.0
        cfg.algo.safe_controller.safe_algo.slack_weight = 1e3
        cfg.algo.safe_controller.safe_algo.control_weight = [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
        ]
    elif safe_algo == "cbf":
        cfg.algo.safe_controller.safe_algo.class_name = "BasicControlBarrierFunction"
        cfg.algo.safe_controller.safe_algo.lambda_cbf = 10.0
        cfg.algo.safe_controller.safe_algo.control_weight = [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
        ]
    elif safe_algo == "rcbf":
        cfg.algo.safe_controller.safe_algo.class_name = "RelaxedControlBarrierFunction"
        cfg.algo.safe_controller.safe_algo.lambda_cbf = 10.0
        cfg.algo.safe_controller.safe_algo.slack_weight = 1e3
        cfg.algo.safe_controller.safe_algo.control_weight = [
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
        ]
    elif safe_algo == "pfm":
        cfg.algo.safe_controller.safe_algo.class_name = "BasicPotentialFieldMethod"
        cfg.algo.safe_controller.safe_algo.c_pfm = 1.0
    elif safe_algo == "sma":
        cfg.algo.safe_controller.safe_algo.class_name = "BasicSlidingModeAlgorithm"
        cfg.algo.safe_controller.safe_algo.c_sma = 1.0

    if cfg.algo.safe_controller.safe_algo.class_name != "ByPassSafeControl":
        if "Single" in cfg.robot.cfg.class_name:
            cfg.algo.safe_controller.safe_algo.control_weight = cfg.algo.safe_controller.safe_algo.control_weight[:7]

    # --------------------- Config Safe Control Index --------------------- #
    safety_index = kwargs.get("safety_index", "si1")  # Default to 'si1' if not provided
    if safety_index == "si1":
        cfg.algo.safe_controller.safety_index.class_name = "FirstOrderCollisionSafetyIndex"
    elif safety_index == "si1a":
        cfg.algo.safe_controller.safety_index.class_name = "FirstOrderCollisionSafetyIndexApprox"
    elif safety_index == "si2":
        cfg.algo.safe_controller.safety_index.class_name = "SecondOrderCollisionSafetyIndex"
        cfg.algo.safe_controller.safety_index.phi_n = 1.0
        cfg.algo.safe_controller.safety_index.phi_k = 1.0
    elif safety_index == "si2a":
        cfg.algo.safe_controller.safety_index.class_name = "SecondOrderCollisionSafetyIndexApprox"
        cfg.algo.safe_controller.safety_index.phi_n = 1.0
        cfg.algo.safe_controller.safety_index.phi_k = 1.0
    elif safety_index == 'si2nn':
        cfg.algo.safe_controller.safety_index.class_name = "SecondOrderNNCollisionSafetyIndex"
        cfg.algo.safe_controller.safety_index.phi_n = 2.0
        cfg.algo.safe_controller.safety_index.phi_k = 1.0
        cfg.algo.safe_controller.safety_index.phi_nn_path = "n_2_scalar.onnx"

    cfg.algo.safe_controller.safety_index.enable_self_collision = False
    cfg.algo.safe_controller.safety_index.min_distance['environment'] = 0.0
    cfg.algo.safe_controller.safety_index.min_distance['self'] = 0.0

    return cfg

def config_pipeline(cfg: PipelineConfig, **kwargs):
    """Configure pipeline settings."""
    cfg.robot.cfg.class_name = kwargs.get("robot_cfg")
    cfg.max_num_steps = kwargs.get("max_steps", cfg.max_num_steps)
    cfg.enable_logger = False
    cfg.enable_plotter = False
    cfg.enable_safe_zone_render = False
    cfg.metric_selection.dof_pos = True
    cfg.metric_selection.dof_vel = True
    cfg.metric_selection.dist_goal_base = False
    cfg.metric_selection.trigger_safe_controller = False
    
    return cfg

def run(**kwargs):
    """Main execution block to run the benchmark pipeline."""
    global _ACTIVE_PIPELINE

    # Generate initial pipeline configuration
    cfg = PipelineConfig()
    
    # Apply configuration modules in order
    cfg = config_pipeline(cfg, **kwargs)
    cfg = config_task_module(cfg, **kwargs)
    cfg = config_agent_module(cfg, **kwargs)
    cfg = config_policy_module(cfg, **kwargs)
    cfg = config_safety_module(cfg, **kwargs)

    # Run the pipeline
    print(f"[run_gen3_teleop_sim] Using spark_pipeline from: {spark_pipeline.__file__}")
    if cfg.env.agent.save_video:
        requested_path = cfg.env.agent.video_path or "logs/spark_gen3_sim_<timestamp>.mp4"
        print(
            "[run_gen3_teleop_sim] Video recording requested: "
            f"path={requested_path}, fps={cfg.env.agent.video_fps}, "
            f"stride={cfg.env.agent.video_stride}, max_frames={cfg.env.agent.video_max_frames}, "
            f"alpha_scale={cfg.env.agent.video_alpha_scale}, "
            f"resolution={cfg.env.agent.video_width}x{cfg.env.agent.video_height}"
        )
    else:
        print("[run_gen3_teleop_sim] Video recording disabled. Pass --save_video to enable it.")

    pipeline = Pipeline(cfg)
    _ACTIVE_PIPELINE = pipeline
    try:
        pipeline.run(save_path = kwargs.get("save_path", None))
    finally:
        _ACTIVE_PIPELINE = None
    
    return

if __name__ == "__main__":
    def _request_clean_shutdown(signum, frame):
        global _INTERRUPT_COUNT
        _INTERRUPT_COUNT += 1
        signame = signal.Signals(signum).name
        if _INTERRUPT_COUNT == 1:
            print(f"\n{signame} received. Stopping teleop and finalizing video/log files...")
            if _ACTIVE_PIPELINE is not None:
                if hasattr(_ACTIVE_PIPELINE, "request_stop"):
                    _ACTIVE_PIPELINE.request_stop()
                else:
                    setattr(_ACTIVE_PIPELINE, "stop_requested", True)
            return

        print(f"\n{signame} received again. Exiting immediately.")
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _request_clean_shutdown)

    parser = argparse.ArgumentParser(description="Run Gen3 SPARK teleop simulation.")
    parser.add_argument("--save_video", action="store_true", default=_env_flag("SPARK_SAVE_VIDEO", False), help="Save the MuJoCo/SPARK simulation render as an MP4.")
    parser.add_argument("--video_path", type=str, default=os.getenv("SPARK_VIDEO_PATH", ""), help="Output MP4 path. Defaults to logs/spark_gen3_sim_<timestamp>.mp4")
    parser.add_argument("--video_fps", type=float, default=float(os.getenv("SPARK_VIDEO_FPS", "80.0")))
    parser.add_argument("--video_stride", type=int, default=int(os.getenv("SPARK_VIDEO_STRIDE", "1")), help="Record every N sim render calls to limit file size.")
    parser.add_argument("--video_max_frames", type=int, default=int(os.getenv("SPARK_VIDEO_MAX_FRAMES", "2000")))
    parser.add_argument("--video_status_interval", type=int, default=int(os.getenv("SPARK_VIDEO_STATUS_INTERVAL", "50")), help="Print a recording status message every N captured frames.")
    parser.add_argument("--video_alpha_scale", type=float, default=float(os.getenv("SPARK_VIDEO_ALPHA_SCALE", "0.35")), help="Scale debug geometry alpha in the saved MP4. Lower values make overlays more transparent.")
    parser.add_argument("--video_width", type=int, default=int(os.getenv("SPARK_VIDEO_WIDTH", "1280")), help="Saved MP4 render width in pixels.")
    parser.add_argument("--video_height", type=int, default=int(os.getenv("SPARK_VIDEO_HEIGHT", "720")), help="Saved MP4 render height in pixels.")
    parser.add_argument("--max_steps", type=int, default=int(os.getenv("SPARK_MAX_STEPS", "-1")), help="Number of control-loop steps to run. Use -1 for teleop until interrupted.")
    parser.add_argument("--disable_viewer", action="store_true", help="Record/render without opening the passive MuJoCo viewer window.")
    args = parser.parse_args()

    ROBOT_CFG_LIST = [
        "Gen3SingleDynamic1Config",
        "Gen3SingleDynamic1CollisionConfig"
    ]

    AGENT_CFG_LIST = [
        "Gen3MujocoFixedBaseAgent",
    ]
    
    run(robot_cfg = "Gen3SingleDynamic1CollisionConfig",
        agent_cfg = "Gen3MujocoFixedBaseAgent",
        safe_algo = "rssa",
        safety_index = "si1",
        save_video = args.save_video,
        video_path = args.video_path,
        video_fps = args.video_fps,
        video_stride = args.video_stride,
        video_max_frames = args.video_max_frames,
        video_status_interval = args.video_status_interval,
        video_alpha_scale = args.video_alpha_scale,
        video_width = args.video_width,
        video_height = args.video_height,
        max_steps = args.max_steps,
        enable_viewer = not args.disable_viewer,
        )
