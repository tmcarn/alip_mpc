import numpy as np
import time
from constants import *
import pinocchio as pin

from env import BipedEnv

from swingtraj import SwingTrajectory
from torsotraj import TorsoYawTrajectory, Rz, yaw_from_R

from alip_mpc import ALIP_MPC
from wbc import WholeBodyController, WBCReference, WBCInfeasible

from intention import BoxGeometry, HANDS, quat_wxyz_to_R
from push import PushForceController
from object_impedence import ObjectImpedance, GraspForceDistribution

from debug_viz import DebugVisualizer
from logger import Logger

class WalkingController:
    def __init__(self, model, data, dt, mpc, wbc, swing_planner, torso_yaw_planner, alip_augment=True):
        self.pin_model = model
        self.pin_data = data

        # ALIP augmentation: give the ALIP-MPC the planned push torque about the stance foot (tau_ext).
        # False -> regular ALIP-MPC (plans as if there were no push; the WBC still pushes).
        self.alip_augment = alip_augment

        self.feet = ["right_foot", "left_foot"]
        self.stance_foot = self.feet[1]
        self.stance_id = self.pin_model.getFrameId(self.stance_foot, pin.FrameType.BODY)

        self.swing_foot = self.feet[0]
        self.swing_id = self.pin_model.getFrameId(self.swing_foot, pin.FrameType.BODY)
        
        self.torso_id = self.pin_model.getFrameId("torso", pin.FrameType.BODY)

        self.T_s = STEP_DURATION  # step duration in seconds
        self.dt = dt  # control timestep

        self.steps_per_phase = int(self.T_s / self.dt)
        self.replan_every = max(1, int(round(REPLAN_PERIOD / self.dt)))  # ticks between mid-step re-solves
        self.phase_counter = self.steps_per_phase # initialized to force a switch immediately (stance = left, swing = right)

        self.mpc:ALIP_MPC = mpc
        self.wbc:WholeBodyController = wbc

        self.swing_planner:SwingTrajectory = swing_planner
        self.torso_yaw_planner:TorsoYawTrajectory = torso_yaw_planner

        self.object_impedance = ObjectImpedance()
        self.grasp = GraspForceDistribution()   # w_des -> push force per hand (grasp map, push-only)

        self.cmd_lin_vel = np.array([0.5, 0.0])  # [forward, lateral] command velocity, body (stance foot) frame
        self.cmd_yaw_rate = 0.0  # yaw rate command (rad/s)

        # Robot follows the box heading: cmd_yaw_rate is recomputed at each touchdown
        self.follow_box = True
        self.follow_e_head = 0.0  # push direction - robot heading (rad), kept for logging

        self.final_swing_target = None
        self.swing_target = None
        self.com_pos = None

        # Hand targets fixed to the box: contact points in the BOX frame (HANDS order), set with
        # set_hand_contacts(), pressed push_depth into the face along the inward normal
        self.hand_contacts_obj = None    # (2, 3) contact points, box frame
        self.hand_normals_obj = None     # (2, 3) outward face normals, box frame
        self.hand_vel_ff = True          # feed the box's velocity forward (False -> v_des = 0, hands lag)

        # Planned push force; sets each hand's depth inside the face (normal-force admittance)
        self.push = PushForceController(dt, BOX_MASS, BOX_MU)

        # box state, updated every tick with set_box_state()
        self.box_pos, self.box_R = None, None
        self.box_vel, self.box_omega = np.zeros(3), np.zeros(3)
        self.box_yaw = 0.0
        self.box_pose2d, self.box_vel2d = np.zeros(3), np.zeros(3)

        # Object impedance: subgoal (x, y, yaw) and desired wrench on the box (Fx, Fy, Mz), world frame.
        # With use_grasp_forces, its grasp-map split per hand is the planned hand force (depth loop,
        # WBC, MPC); False goes back to the open-loop equal split F_des/2.
        self.use_grasp_forces = True
        self.box_subgoal = None
        self.box_vel_subgoal = np.zeros(3)
        self.w_des = np.zeros(3)
        self.hand_f_imp = np.zeros(len(HANDS))   # push force per hand from the grasp map (N), HANDS order

    def set_hand_contacts(self, points_obj, normals_obj):
        '''Contact points and outward normals (each (2, 3), HANDS order) in the box frame.'''
        self.hand_contacts_obj = np.asarray(points_obj, dtype=float)
        self.hand_normals_obj = np.asarray(normals_obj, dtype=float)

    def set_box_state(self, pos, R, vel, omega):
        '''Box pose and velocity, world frame (omega in world frame too).'''
        self.box_pos, self.box_R, self.box_vel, self.box_omega = pos, R, vel, omega

    def update_box_state(self, env:BipedEnv):
        box_pos, box_quat, box_vel, box_omega_local = env.get_box_state()
        box_R = quat_wxyz_to_R(box_quat)
        # MuJoCo free joint: linear vel is world frame, angular vel is LOCAL (box) frame
        self.box_pos, self.box_R, self.box_vel, self.box_omega = box_pos, box_R, box_vel, box_R @ box_omega_local

        # planar state for the object impedance: (x, y, yaw) and (vx, vy, yaw rate), world frame
        self.box_yaw = yaw_from_R(box_R)   # atan2(R[1,0], R[0,0])
        self.box_pose2d = np.array([box_pos[0], box_pos[1], self.box_yaw])
        self.box_vel2d = np.array([box_vel[0], box_vel[1], self.box_omega[2]])
        return box_pos, box_R

    def compute_box_wrench(self):
        '''
        Object-level impedance: desired planar wrench on the box, world frame,
        w_des = -K (x_b - x_sg) - D (xd_b - xd_sg) + w_fric.  Call after update_box_state().
        '''
        x_err = self.box_pose2d - self.box_subgoal                 # box - subgoal
        # heading row: steer the push direction at the subgoal far away, goal yaw close in
        push_dir = self.push_direction()   # into the pushed face, world xy
        x_err[2] = self.object_impedance.blended_heading_error(self.box_pose2d, self.box_subgoal, push_dir)
        xd_err = self.box_vel2d - self.box_vel_subgoal
        w_fric = self.object_impedance.compute_friction_wrench(self.box_vel2d, x_err, BOX_MU)
        self.w_des = self.object_impedance.compute_desired_wrench(x_err, xd_err, w_fric)
        return self.w_des

    def push_direction(self):
        '''Push direction d in the world xy plane: mean inward normal of the pushed face (= -n).'''
        return -np.mean(self.hand_normals_obj @ self.box_R.T, axis=0)[:2]

    def compute_follow_command(self):
        '''
        Robot follows the box heading. Called once per step, at touchdown, before the swing and
        torso planners are reset (they advance the heading by cmd_yaw_rate * T_s):
            e_head       = wrap(angle(d) - psi_robot)       psi_robot = last landing heading
            cmd_yaw_rate = clip(omega_box + K_h e_head, +-max)
        omega_box is the feed-forward (turn with the box); K_h e_head removes the misalignment.
        psi_robot is the planner's landing heading, not the torso yaw (which sways with the gait).
        '''
        if not self.follow_box or self.box_R is None or self.hand_normals_obj is None:
            return self.cmd_yaw_rate
        d = self.push_direction()
        psi_face = np.arctan2(d[1], d[0])
        psi_robot = self.swing_planner.target_yaw
        self.follow_e_head = float(np.arctan2(np.sin(psi_face - psi_robot), np.cos(psi_face - psi_robot)))
        rate = self.box_omega[2] + FOLLOW_K_HEADING * self.follow_e_head
        self.cmd_yaw_rate = float(np.clip(rate, -FOLLOW_YAW_RATE_MAX, FOLLOW_YAW_RATE_MAX))
        return self.cmd_yaw_rate

    def compute_hand_forces(self, active=None):
        '''
        Split w_des over the hands with the grasp map (push-only, HAND_F_MIN..HAND_F_MAX per hand).
        Call after compute_box_wrench(). Returns the push force magnitude per hand (HANDS order).
        active: hands allowed to push; None = all (what they WOULD push if on the box).
        '''
        r = self.hand_contacts_obj @ self.box_R.T    # box center -> contact, world frame
        n = self.hand_normals_obj @ self.box_R.T     # outward normals, world frame
        self.hand_f_imp = self.grasp.distribute(self.w_des, r, n, active)
        return self.hand_f_imp

    def box_wrench_from_hand_forces(self, forces_on_robot):
        '''
        Planar wrench (Fx, Fy, Mz) on the box about its center from hand forces ON THE ROBOT
        ({hand: (3,) or None}, world frame): the box feels the reaction -f at each contact point.
        '''
        w = np.zeros(3)
        for i, h in enumerate(HANDS):
            f_robot = forces_on_robot.get(h)
            if f_robot is None:
                continue
            f_box = -np.asarray(f_robot)
            r = self.box_R @ self.hand_contacts_obj[i]   # box center -> contact, world frame
            w += np.array([f_box[0], f_box[1], r[0] * f_box[1] - r[1] * f_box[0]])
        return w

    def hand_normals_world(self):
        '''{hand: outward box face normal at its contact (3,), world frame}.'''
        return {h: self.box_R @ self.hand_normals_obj[i] for i, h in enumerate(HANDS)}

    def update_push_force(self, f_meas):
        '''
        Track the planned push force: adjust each hand's depth from its measured contact force.
        With use_grasp_forces, the per-hand set-point is the grasp-map split of w_des
        (call compute_hand_forces() first); otherwise the open-loop equal split F_des/2.
        '''
        if self.use_grasp_forces:
            self.push.set_hand_forces({h: self.hand_f_imp[i] for i, h in enumerate(HANDS)})
        else:
            self.push.set_hand_forces(None)
        self.push.update(f_meas, self.hand_normals_world())

    def get_planned_hand_forces(self):
        '''{hand: planned force ON the robot (3,), world frame, or None if that hand isn't engaged}.'''
        return self.push.planned_hand_forces(self.hand_normals_world())

    def get_push_torque(self):
        '''
        Planned hand-force torque about the stance foot, stance foot frame, [tau_x, tau_y] for the
        ALIP-MPC: sum_h (c_h - p_stance) x f_h, with c_h the planned contact point on the box face.
        Uses self.R_stance_yaw, so call after get_ALIP_state(). Returns None when no hand is engaged.
        '''
        forces = self.get_planned_hand_forces()
        if all(f is None for f in forces.values()):
            return None
        p_st = self.get_foot_pos(self.stance_foot)
        tau = np.zeros(3)
        for i, h in enumerate(HANDS):
            if forces[h] is None:
                continue
            c_w = self.box_pos + self.box_R @ self.hand_contacts_obj[i]  # contact point, world
            tau += np.cross(c_w - p_st, forces[h])
        return (self.R_stance_yaw.T @ tau)[:2]

    def get_hand_reference(self):
        '''
        Hand targets attached to the box: p = p_box + R_box @ (c - depth * n), so they move and rotate
        with the box. The depth per hand comes from the push force controller.
        Velocity of a point rigidly attached to the box: v = v_box + w_box x (p - p_box).
        Returns {hand: (pos (3,), vel (3,) or None)}, world frame.
        '''
        refs = {}
        for i, hand in enumerate(HANDS):
            p_obj = self.hand_contacts_obj[i] - self.push.depth[hand] * self.hand_normals_obj[i]  # inside the face
            r = self.box_R @ p_obj                       # box center -> target, world frame
            pos = self.box_pos + r
            vel = self.box_vel + np.cross(self.box_omega, r) if self.hand_vel_ff else None
            refs[hand] = (pos, vel)
        return refs

    def get_ALIP_state(self, q, dq):
        '''
        Map Robot Configuration to ALIP State [x_com, y_com, L_x, L_y],
        expressed in the stance foot frame: origin at the stance foot, axes rotated
        by the stance foot's measured yaw (x = foot forward, y = foot left, z = world up).
        '''
        # Compute CoM position and velocity
        pin.forwardKinematics(self.pin_model, self.pin_data, q, dq)
        pin.computeCentroidalMomentum(self.pin_model, self.pin_data, q, dq)
        pin.centerOfMass(self.pin_model, self.pin_data, q)
        com_pos = self.pin_data.com[0]
        self.com_pos = com_pos
        com_vel = self.pin_data.vcom[0]
        L_com = self.pin_data.hg.angular

        # Compute Lx, Ly using: L_contact = L_com + (r x m * v_com)
        m = self.pin_data.mass[0]  # total mass of robot

        # stance foot position
        stance_foot_pos = self.get_foot_pos(self.stance_foot)
        r = com_pos - stance_foot_pos  # vector from stance foot to CoM
        
        L_contact = L_com + np.cross(r, m * com_vel)  # total angular momentum about contact point

        # Rotate the world-aligned vectors into the stance foot frame (yaw only, so z stays
        # gravity-up and the planar ALIP model is unchanged). r and L are both vectors,
        # so they rotate the same way.
        R_stance = self.get_foot_rot(self.stance_foot)
        self.R_stance_yaw = Rz(yaw_from_R(R_stance))  # stance frame -> world (reused to map u back)
        r_st = self.R_stance_yaw.T @ r
        L_st = self.R_stance_yaw.T @ L_contact

        return np.concatenate([r_st[:2], L_st[:2]])  # x, y com position and Lx, Ly (contact angular momentum), stance foot frame

    def get_foot_pos(self, foot_name):
        foot_id = self.pin_model.getFrameId(foot_name, pin.FrameType.BODY)  # BODY: sites share these names
        foot_pos = self.pin_data.oMf[foot_id].translation.copy()  # world frame position (3,)
        return foot_pos

    def get_foot_rot(self, foot_name):
        foot_id = self.pin_model.getFrameId(foot_name, pin.FrameType.BODY)  # BODY: sites share these names
        foot_rot = self.pin_data.oMf[foot_id].rotation.copy()  # world frame rotation (3, 3)
        return foot_rot

    def replan(self, q, dq, t_elapsed):
        '''Re-solve the MPC mid-step and move the swing foot's landing target.'''
        x = self.get_ALIP_state(q, dq)  # stance foot frame
        u_st = self.mpc.solve_mpc(x, self.cmd_lin_vel, self.stance_foot, t_elapsed=t_elapsed, verbose=False,
                                  tau_ext=self.get_push_torque() if self.alip_augment else None)  # planned hand-force torque
        u = self.R_stance_yaw @ np.array([u_st[0], u_st[1], 0.0])  # -> world frame
        self.final_swing_target = self.get_foot_pos(self.stance_foot) + u
        self.final_swing_target[2] = 0.05
        self.swing_planner.update_target(self.final_swing_target)

    def compute_action(self, q, dq):
        ''' 
        Input: q, dq, and t, 
        Output: tau
        '''
        swing_pos = self.get_foot_pos(self.swing_foot)

        past_min = self.phase_counter >= int(MIN_FRAC * self.steps_per_phase)
        past_max = self.phase_counter >= int(MAX_FRAC * self.steps_per_phase)
        touched_down = past_min and swing_pos[2] <= HEIGHT_EPS

        first_step = self.final_swing_target is None  # always plan on the first tick
        if touched_down or past_max or first_step:
        # if self.phase_counter >= self.steps_per_phase: # impact has occured
            self.phase_counter = 0

            # the foot that was swinging has landed -> becomes new stance foot and vice versa
            self.stance_foot, self.swing_foot = self.swing_foot, self.stance_foot

            # latch the new stance foot's heading at touchdown: hold it level at that yaw
            self.stance_foot_rot_target = Rz(yaw_from_R(self.get_foot_rot(self.stance_foot)))

            # robot follows the box heading: yaw rate for this step (used by the planner resets below)
            self.compute_follow_command()

            # Only on impact, calculate next footstep location
            x = self.get_ALIP_state(q, dq)
            # print("ALIP STATE: ", x)
            u_st = self.mpc.solve_mpc(x, self.cmd_lin_vel, self.stance_foot,
                                      tau_ext=self.get_push_torque() if self.alip_augment else None)  # stance foot frame, planned hand-force torque
            u = self.R_stance_yaw @ np.array([u_st[0], u_st[1], 0.0])          # -> world frame
            new_stance_pos = self.get_foot_pos(self.stance_foot)
            self.final_swing_target = new_stance_pos + u
            self.final_swing_target[2] = 0.05

            # self.final_swing_target = self.get_foot_pos(self.swing_foot) # Used for standing still
            self.swing_planner.reset(self.get_foot_pos(self.swing_foot), self.final_swing_target,
                                     self.get_foot_rot(self.swing_foot), self.cmd_yaw_rate) # (Initial Position , Final Position, Initial Rotation, Cmd Yaw Rate)
            self.torso_yaw_planner.reset(self.pin_data.oMf[self.torso_id].rotation, self.cmd_yaw_rate) # (Initial Rotation, Cmd Yaw Rate)

        # --- mid-step re-solve (Gibson et al. Eq. 9) ---
        # Re-plan from the measured state, predicted to the end of the step, so model errors
        # during the step (e.g. while turning) are corrected before touchdown.
        elif (self.phase_counter % self.replan_every == 0
              and self.phase_counter < REPLAN_FREEZE_FRAC * self.steps_per_phase):
            self.replan(q, dq, self.phase_counter * self.dt)

        # print("Swing Foot Position:", self.get_foot_pos(self.swing_foot))
        # --- per-tick swing target ---
        t_phase = self.phase_counter * self.dt

        # Foot Position and Velocity Targets
        self.swing_target = self.swing_planner.get_target(t_phase)
        self.swing_vel_target = self.swing_planner.get_velocity(t_phase)

        # Foot Rotation and Angular Velocity Targets
        self.swing_foot_rot_target = self.swing_planner.get_rot_target(t_phase)
        self.swing_foot_ang_vel_target = self.swing_planner.get_ang_velocity(t_phase)

        # Torso Rotation and Angular Velocity Targets
        self.torso_yaw_target = self.torso_yaw_planner.get_target(t_phase)
        self.torso_yaw_vel_target = self.torso_yaw_planner.get_velocity(t_phase)

        # Caluclate tau, based on swing foot and swing target
        # --- WBC ---
        hand_ref = self.get_hand_reference()  # hands on the box contact points, moving with the box
        hand_force = self.get_planned_hand_forces()  # planned (not measured) force, only while engaged
        ref = WBCReference(
            swing_pos=self.swing_target,
            swing_vel=self.swing_vel_target,
            swing_rot=self.swing_foot_rot_target,
            swing_omega=self.swing_foot_ang_vel_target,
            stance_rot=self.stance_foot_rot_target,   # stance_omega defaults to zero
            torso_rot=self.torso_yaw_target,
            torso_omega=self.torso_yaw_vel_target,
            right_hand_pos=hand_ref["right_hand"][0],
            right_hand_vel=hand_ref["right_hand"][1],
            right_hand_force=hand_force["right_hand"],
            left_hand_pos=hand_ref["left_hand"][0],
            left_hand_vel=hand_ref["left_hand"][1],
            left_hand_force=hand_force["left_hand"],
        )

        tau = self.wbc.compute_control(q, dq, ref, self.stance_foot)
        tau = np.clip(tau, -self.wbc.tau_limits, self.wbc.tau_limits)

        self.phase_counter += 1

        return tau


def run(log_path="logs/run.npz", headless=False, record=True, duration=None, verbose=True, alip_augment=True):
    '''
    alip_augment: give the ALIP-MPC the planned push torque (False -> regular ALIP-MPC)
    log_path: where the run log is saved (plot with: python plot_log.py <log_path>)
    headless: no viewer, no debug drawing, no real-time pacing (batch runs, e.g. mass_study.py)
    record:   save <log_path>_sagittal.mp4 and <log_path>_top_down.mp4
    duration: stop after this much sim time (s); None -> until the viewer is closed
    verbose:  print the push force status line every 0.1 s
    '''
    env = BipedEnv(SCENE_PATH, headless=headless)
    q, dq = env.reset()
    q, dq = env.set_joint_angles(ARM_SETPOINTS)  # start the arms at their setpoints (no initial swing)

    pin_model, _, _ = pin.buildModelsFromMJCF(ROBOT_PATH)  # robot only (no box)
    pin_data = pin_model.createData()

    pin.computeAllTerms(pin_model, pin_data, q, dq)
    pin.updateFramePlacements(pin_model, pin_data)

    dt = env.mj_model.opt.timestep
    T_s = STEP_DURATION

    mpc = ALIP_MPC(T_s, H=H, dt_control=dt)
    swing = SwingTrajectory(clearance=0.1)
    torso_yaw = TorsoYawTrajectory(yaw_init=0.0)
    
    # Arm posture to hold: the arm entries of q_ref (= ARM_SETPOINTS, set above)
    wbc = WholeBodyController(pin_model, pin_data, tau_limits=env.tau_limits, q_ref=q)

    controller = WalkingController(pin_model, pin_data, dt, mpc, wbc, swing, torso_yaw, alip_augment=alip_augment)
    print(f"ALIP-MPC: {'augmented with the push torque' if alip_augment else 'regular (no push torque)'}")

    # Pick the hand contacts once: both hands on the face opposite the push direction,
    # symmetric about the push line through the box center (box frame, so they move with it)
    box_geom = BoxGeometry.from_mujoco(env.mj_model, "box_geom")
    box_pos, box_R = controller.update_box_state(env)
    push_dir = np.array([1.0, 0.0])          # world push direction (x)
    pts, nrm, centered = box_geom.hand_push_points(push_dir, box_pos, box_R,
                                                   push_height=0.90, hand_spacing=0.5)
    controller.set_hand_contacts(pts, nrm)

    viz = None if headless else DebugVisualizer(env.viewer)

    logger = Logger()
    LOG_PATH = log_path
    LOG_EVERY = 10              # log every N ticks (10 ms)

    # Box subgoal for the object impedance. w_des is logged only (the hands still push open loop).
    box_pos_subgoal = np.array([6.0, 0.0, 0.0])  # world frame, (x, y, yaw); box starts at x = 1.2
    box_vel_subgoal = np.array([0.0, 0.0, 0.0])  # world frame, (dx, dy, omega)
    controller.box_subgoal = box_pos_subgoal
    controller.box_vel_subgoal = box_vel_subgoal
    
    # save logs/run_sagittal.mp4 and logs/run_top_down.mp4 (sim-time 30 fps)
    if record:
        env.start_recording(cameras=("sagittal", "top_down"), path_prefix=LOG_PATH[:-4], fps=30)

    n_ticks = 200000 if duration is None else int(round(duration / dt))
    try:
        for i in range(n_ticks):
            q, dq = env.get_joint_state()
            pin.computeAllTerms(pin_model, pin_data, q, dq)
            pin.updateFramePlacements(pin_model, pin_data)

            controller.update_box_state(env)
            controller.compute_box_wrench()   # object impedance w_des
            controller.compute_hand_forces()  # grasp-map split of w_des per hand

            # measured contact force: only used to track the planned push force (not for planning)
            f_hand = env.get_hand_contact_forces()  # force ON the robot, world frame
            controller.update_push_force(f_hand)    # set-point = grasp-map forces (use_grasp_forces)

            tau = controller.compute_action(q, dq)
            env.step(tau)
            env.record_frame()   # no-op unless recording and a frame is due

            # --- data log (forces on the robot, world frame) ---
            if i % LOG_EVERY == 0:
                f_foot = env.get_foot_contact_forces()
                f_plan = controller.get_planned_hand_forces()
                n_w = controller.hand_normals_world()
                b_pos, b_R = controller.box_pos, controller.box_R
                b_yaw = controller.box_yaw
                pos_err = box_pos_subgoal[:2] - b_pos[:2]
                yaw_err = np.arctan2(np.sin(box_pos_subgoal[2] - b_yaw), np.cos(box_pos_subgoal[2] - b_yaw))
                push_dir_w = -n_w["right_hand"][:2]        # into the face = push direction
                v_along = float(controller.box_vel[:2] @ push_dir_w)
                imp = controller.object_impedance
                lam = getattr(wbc, "lambda_contact", np.full(3, np.nan))
                logger.log(
                    i * dt,
                    foot_force_right=f_foot["right_foot"],
                    foot_force_left=f_foot["left_foot"],
                    stance_is_left=float(controller.stance_foot == "left_foot"),
                    tau=tau.copy(),                         # WBC joint torques (dof order, see plot_log.TAU_NAMES)
                    wbc_stance_force=lam[:3],               # planned stance force from the WBC QP
                    hand_force_right=f_hand["right_hand"],  # measured
                    hand_force_left=f_hand["left_hand"],
                    hand_fn_right=float(f_hand["right_hand"] @ n_w["right_hand"]),  # normal (push) part
                    hand_fn_left=float(f_hand["left_hand"] @ n_w["left_hand"]),
                    # planned (applied) normal force per hand: the set-point while engaged, else 0
                    hand_fn_planned_right=controller.push.F_set["right_hand"] if f_plan["right_hand"] is not None else 0.0,
                    hand_fn_planned_left=controller.push.F_set["left_hand"] if f_plan["left_hand"] is not None else 0.0,
                    hand_fn_openloop=controller.push.F_des_hand,   # open-loop equal split, for comparison
                    box_pos=b_pos.copy(),
                    box_yaw=b_yaw,
                    box_vel=controller.box_vel.copy(),
                    box_omega=controller.box_omega.copy(),
                    box_pos_err=pos_err,                    # goal - box, world xy
                    box_pos_err_norm=float(np.linalg.norm(pos_err)),
                    box_yaw_err=yaw_err,
                    box_vel_err=float(box_vel_subgoal[:2] @ push_dir_w) - v_along,
                    # object impedance (Fx, Fy, Mz on the box, world frame)
                    box_w_des=controller.w_des.copy(),
                    box_w_spring=imp.w_spring.copy(),
                    box_w_damper=imp.w_damper.copy(),
                    box_w_fric=imp.w_fric.copy(),
                    # steering blend (rad): e_psi = b e_steer + (1 - b) e_goal
                    box_e_steer=imp.e_steer,
                    box_e_goal=imp.e_goal,
                    box_e_psi=imp.e_psi,
                    box_blend=imp.blend,
                    # robot follows the box heading
                    follow_e_head=controller.follow_e_head,
                    cmd_yaw_rate=controller.cmd_yaw_rate,
                    robot_heading=controller.swing_planner.target_yaw,
                    box_w_planned=controller.box_wrench_from_hand_forces(f_plan),  # planned forces, engaged hands only
                    box_w_meas=controller.box_wrench_from_hand_forces(f_hand),     # measured at the hands
                    use_grasp_forces=float(controller.use_grasp_forces),
                    # grasp-map force distribution of w_des (push force per hand, HANDS order)
                    hand_f_imp=controller.hand_f_imp.copy(),
                    box_w_grasp=controller.grasp.w_achieved.copy(),   # G f: what those forces would produce
                    grasp_saturated=float(controller.grasp.saturated),
                )

            # --- push force tracking: planned vs measured normal force per hand ---
            if verbose and i % int(0.1 / dt) == 0:
                box_pos, _, box_vel, _ = env.get_box_state()
                p = controller.push
                # gap from each hand site to the box surface along the outward normal (> 0: not touching)
                n_w = controller.hand_normals_world()
                hand_ref = controller.get_hand_reference()
                gap, miss = {}, {}
                for i_h, h in enumerate(HANDS):
                    p_hand = pin_data.oMf[wbc.right_hand_id if h == "right_hand" else wbc.left_hand_id].translation
                    c_w = box_pos + controller.box_R @ controller.hand_contacts_obj[i_h]  # contact point on the face
                    gap[h] = float((p_hand - c_w) @ n_w[h])
                    miss[h] = float(np.linalg.norm(hand_ref[h][0] - p_hand))            # distance to target
                torso_x = pin_data.oMf[controller.torso_id].translation[0]
                print(f"t={i*dt:5.2f}  F_set r/l={p.F_set['right_hand']:4.1f}/{p.F_set['left_hand']:4.1f} N"
                      f"  Fn r/l={p.F_n_meas['right_hand']:5.1f}/{p.F_n_meas['left_hand']:5.1f} N"
                      f"  depth r/l={p.depth['right_hand']*100:4.1f}/{p.depth['left_hand']*100:4.1f} cm"
                      f"  gap r/l={gap['right_hand']*100:+5.1f}/{gap['left_hand']*100:+5.1f} cm"
                      f"  target miss r/l={miss['right_hand']*100:4.1f}/{miss['left_hand']*100:4.1f} cm"
                      f"  torso x={torso_x:.3f}  box x={box_pos[0]:.3f} vx={box_vel[0]:+.3f}"
                      f"  engaged r/l={int(p.engaged['right_hand'])}/{int(p.engaged['left_hand'])}")

            if headless:
                continue
            viz.draw(
                env.mj_data,
                None,                 # {"right_foot": id, "left_foot": id}
                #swing_target=None, # yellow sphere (the current swing foot tracking target)
                #footstep_plan=controller.final_swing_target, # magenta sphere (the MPC landing spot)
                #com=controller.com_pos,
                # torso_body_id=env.torso,
                # draw_world=True,
                box_goal=box_pos_subgoal,   # translucent green ghost of the box at its target pose
                box_half_size=BOX_DIM / 2,
            )

            if not env.viewer.is_running():   # closing the viewer ends the run (and saves the log)
                break
            env.render()
            time.sleep(dt*0.25)
    except KeyboardInterrupt:
        pass
    except WBCInfeasible as e:
        print(f"t={i*dt:5.2f}  {e} — ending run")
    finally:
        import os
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        logger.save(LOG_PATH)
        print(f"saved log to {LOG_PATH}")
        env.close()



if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/run.npz", help="run log path")
    ap.add_argument("--headless", action="store_true", help="no viewer (plain python is fine)")
    ap.add_argument("--no-record", action="store_true", help="don't save the mp4s")
    ap.add_argument("--duration", type=float, default=None, help="sim time to run (s)")
    ap.add_argument("--quiet", action="store_true", help="no per-0.1 s status line")
    ap.add_argument("--no-augment", action="store_true",
                    help="regular ALIP-MPC: don't give it the planned push torque")
    args = ap.parse_args()
    run(log_path=args.log, headless=args.headless, record=not args.no_record,
        duration=args.duration, verbose=not args.quiet, alip_augment=not args.no_augment)