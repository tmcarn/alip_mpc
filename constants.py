STEP_DURATION = 0.30  # seconds
SCENE_PATH = "xml_files/scene.xml"
ROBOT_PATH = "xml_files/humanoid_3D.xml"  # was biped_3d_5dof_leg.xml
H = 4  # MPC horizon length (number of footsteps)

ACTUATOR_LIMIT = 50 # Nm  (unused for humanoid: per-joint limits come from the XML forcerange)
STEP_WIDTH = 0.2 # m (from the stance foot)
Z_H = 1.23 # m  (humanoid standing CoM is 1.31; biped used 1.20 vs 1.29 standing)
MU = 1.0 # friction coefficient

# Arm joint setpoints (degrees), held by a joint-space PD in the WBC.
# All zeros = arms straight out to the sides (T-pose). Ranges: shoulders +/-90,
# right elbow -120..0, left elbow 0..120. E.g. arms down: right roll 80, left roll -80.
ARM_SETPOINTS = {
    "right_shoulder_yaw": 0.0, "right_shoulder_roll": 0.0, "right_shoulder_pitch": 0.0, "right_elbow": 0.0,
    "left_shoulder_yaw":  0.0, "left_shoulder_roll":  0.0, "left_shoulder_pitch":  0.0, "left_elbow":  0.0,
}

G = 9.81

MIN_FRAC = 0.6          # don't even check for touchdown before this fraction of the nominal step
MAX_FRAC = 1.4          # force the switch here regardless, in case contact is never detected
HEIGHT_EPS = 0.06       # just above final_swing_target[2] (0.05) so it triggers on genuine touchdown

REPLAN_PERIOD = 0.004   # s, mid-step MPC re-solve period (paper: 250 Hz)
REPLAN_FREEZE_FRAC = 0.85  # stop re-solving after this fraction of the step (no last-moment target jumps)

# Box properties, shared by the controllers and the sim (BOX_MASS overrides box.xml in env.py)
BOX_DIM = 1.5 # m, full side length (box.xml size="0.75 ..." is the HALF-size)
BOX_MASS = float(__import__("os").environ.get("BOX_MASS", 12.0))  # kg, box mass: set in the sim (overrides box.xml, in env.py) and used by the controllers; env var BOX_MASS overrides it (mass_study.py)
BOX_INERTIA = (BOX_MASS * BOX_DIM**2) / 6  # kg*m^2, about the vertical axis
BOX_MU = 0.5        # box-floor friction coefficient

BOX_DAMPING_RATIO = 1.0 # Critically damped (zeta=1) for the box's impedance model
BOX_NATURAL_FREQUENCY = 3.0  # natural frequency for the box's impedance model
BOX_R_BLEND = 1.0       # m, heading blend radius: steer toward the subgoal beyond it, match the goal yaw at the subgoal
# Robot follows the box: yaw rate command set once per step, at touchdown
FOLLOW_K_HEADING = 0.5 / STEP_DURATION   # 1/s, closes ~half the heading error each step
FOLLOW_YAW_RATE_MAX = 0.4                # rad/s, clip on the yaw rate command

BOX_V_MAX = 0.15      # m/s, box cruise speed far from the subgoal (sets the spring error clip D v_max / K)

# Hand force limits for the grasp-map force distribution (pushing only, per hand, N)
HAND_F_MIN = 0.0    # Unilateral Constraint
HAND_F_MAX = 60.0   # per-hand push limit
