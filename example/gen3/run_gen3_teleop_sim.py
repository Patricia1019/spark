from spark_pipeline import TeleopPipeline as Pipeline
from spark_pipeline import Gen32fTeleopPipelineConfig as PipelineConfig

USE_ROS = True

def config_task_module(cfg: PipelineConfig, **kwargs):
    """Configure task-related settings."""
    cfg.env.task.enable_ros = USE_ROS # enable only when an external ROS teleop source is available
    cfg.env.task.ros_params = dict(
        robot_command_topic = "/gen3_2f/robot_command",
        robot_state_topic   = "/gen3_2f/robot_state",
        robot_joint_vel_topic = "/gen3_2f/robot_joint_velocity",
        robot_ee_pose_topic = "/gen3_2f/robot_ee_pose",
        robot_ee_vel_topic = "/gen3_2f/robot_ee_velocity",
        robot_teleop_topic  = "/gen3_2f/robot_target",
        obstacle_topic      = "/gen3_2f/human_state",
        cart_traj_topic     = "/gen3_2f/cartesian_trajectory",
        agent_pos_topic     = "/gen3_2f/agent_position",
    )
    cfg.env.task.mode = "Velocity"
    # Must be >=1 to consume obstacle data from obstacle_topic.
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
    # Disable manual/debug obstacle source so ROS obstacle topic is the single source of truth.
    cfg.env.agent.obstacle_debug["num_obstacle"] = 0
    cfg.env.agent.use_sim_dynamics = False
    cfg.env.agent.enable_viewer = True
    return cfg

def config_policy_module(cfg: PipelineConfig, **kwargs):
    """Configure policy-related settings."""
    # Use the default policy configuration
    return cfg

def config_safety_module(cfg: PipelineConfig, **kwargs):
    """Configure safety-related settings."""
    # --------------------- Config Safe Control Algorithm --------------------- #
    safe_algo = kwargs.get("safe_algo", "bypass")  # Default to 'bypass' if not provided
    match safe_algo:
        case "bypass":
            cfg.algo.safe_controller.safe_algo.class_name = "ByPassSafeControl"
        
        case "ssa":
            cfg.algo.safe_controller.safe_algo.class_name = "BasicSafeSetAlgorithm"
            cfg.algo.safe_controller.safe_algo.eta_ssa = 0.1
            cfg.algo.safe_controller.safe_algo.control_weight = [
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
            ]
        
        case "rssa":
            cfg.algo.safe_controller.safe_algo.class_name = "RelaxedSafeSetAlgorithm"
            cfg.algo.safe_controller.safe_algo.eta_ssa = 0.1
            cfg.algo.safe_controller.safe_algo.slack_weight = 1e3
            cfg.algo.safe_controller.safe_algo.control_weight = [
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
            ]
        
        case "sss":
            cfg.algo.safe_controller.safe_algo.class_name = "BasicSublevelSafeSetAlgorithm"
            cfg.algo.safe_controller.safe_algo.lambda_sss = 10.0
            cfg.algo.safe_controller.safe_algo.control_weight = [
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
            ]
            
        case "rsss":
            cfg.algo.safe_controller.safe_algo.class_name = "RelaxedSublevelSafeSetAlgorithm"
            cfg.algo.safe_controller.safe_algo.lambda_sss = 10.0
            cfg.algo.safe_controller.safe_algo.slack_weight = 1e3
            cfg.algo.safe_controller.safe_algo.control_weight = [
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
            ]
        
        case "cbf":
            cfg.algo.safe_controller.safe_algo.class_name = "BasicControlBarrierFunction"
            cfg.algo.safe_controller.safe_algo.lambda_cbf = 10.0
            cfg.algo.safe_controller.safe_algo.control_weight = [
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
            ]
            
        case "rcbf":
            cfg.algo.safe_controller.safe_algo.class_name = "RelaxedControlBarrierFunction"
            cfg.algo.safe_controller.safe_algo.lambda_cbf = 10.0
            cfg.algo.safe_controller.safe_algo.slack_weight = 1e3
            cfg.algo.safe_controller.safe_algo.control_weight = [
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # right arm
                1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,  # left arm
            ]
        
        case "pfm":
            cfg.algo.safe_controller.safe_algo.class_name = "BasicPotentialFieldMethod"
            cfg.algo.safe_controller.safe_algo.c_pfm = 1.0
        
        case "sma":
            cfg.algo.safe_controller.safe_algo.class_name = "BasicSlidingModeAlgorithm"
            cfg.algo.safe_controller.safe_algo.c_sma = 1.0

    if cfg.algo.safe_controller.safe_algo.class_name != "ByPassSafeControl":
        if "Single" in cfg.robot.cfg.class_name:
            cfg.algo.safe_controller.safe_algo.control_weight = cfg.algo.safe_controller.safe_algo.control_weight[:7]

    # --------------------- Config Safe Control Index --------------------- #
    safety_index = kwargs.get("safety_index", "si1")  # Default to 'si1' if not provided
    match safety_index:
        case "si1":
            cfg.algo.safe_controller.safety_index.class_name = "FirstOrderCollisionSafetyIndex"
        case "si1a":
            cfg.algo.safe_controller.safety_index.class_name = "FirstOrderCollisionSafetyIndexApprox"
        case "si2":
            cfg.algo.safe_controller.safety_index.class_name = "SecondOrderCollisionSafetyIndex"
            cfg.algo.safe_controller.safety_index.phi_n = 1.0
            cfg.algo.safe_controller.safety_index.phi_k = 1.0
        case "si2a":
            cfg.algo.safe_controller.safety_index.class_name = "SecondOrderCollisionSafetyIndexApprox"
            cfg.algo.safe_controller.safety_index.phi_n = 1.0
            cfg.algo.safe_controller.safety_index.phi_k = 1.0
        case 'si2nn':
            cfg.algo.safe_controller.safety_index.class_name = "SecondOrderNNCollisionSafetyIndex"
            cfg.algo.safe_controller.safety_index.phi_n = 2.0,
            cfg.algo.safe_controller.safety_index.phi_k = 1.0,
            cfg.algo.safe_controller.safety_index.phi_nn_path = "n_2_scalar.onnx"

    cfg.algo.safe_controller.safety_index.enable_self_collision = False
    cfg.algo.safe_controller.safety_index.min_distance['environment'] = 0.0
    cfg.algo.safe_controller.safety_index.min_distance['self'] = 0.0

    return cfg

def config_pipeline(cfg: PipelineConfig, **kwargs):
    """Configure pipeline settings."""
    cfg.robot.cfg.class_name = kwargs.get("robot_cfg")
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
    # Generate initial pipeline configuration
    cfg = PipelineConfig()
    
    # Apply configuration modules in order
    cfg = config_pipeline(cfg, **kwargs)
    cfg = config_task_module(cfg, **kwargs)
    cfg = config_agent_module(cfg, **kwargs)
    cfg = config_policy_module(cfg, **kwargs)
    cfg = config_safety_module(cfg, **kwargs)

    # Run the pipeline
    pipeline = Pipeline(cfg)
    pipeline.run(save_path = kwargs.get("save_path", None))
    
    return

if __name__ == "__main__":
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
        safety_index = "si1"
        )