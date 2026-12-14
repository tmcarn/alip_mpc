import numpy as np
import pinocchio as pin

from constants import *
from env import BipedEnv

from swingtraj import SwingTrajectory
from torsotraj import TorsoYawTrajectory, Rz, yaw_from_R
from alip_mpc import ALIP_MPC
from wbc import LocomotionReference


class WalkingController:
    '''
    Locomotion: ALIP-MPC footstep planning, swing foot and torso yaw trajectories.
    Produces the LocomotionReference (feet + torso) for the WBC each tick.

    Inputs from outside:
        set_command(lin_vel, yaw_rate)   walking command (body / stance-foot frame)
        set_external_contacts(contacts)  planned hand contacts [(point, force ON the robot), ...],
                                         world frame, so the MPC accounts for the push
    '''
    def __init__(self, model, data, env:BipedEnv):
        '''
        model, data: Pinocchio robot model (no box) and its data
        env:         MuJoCo environment (gives the control timestep)
        '''
        self.pin_model = model
        self.pin_data = data

        dt = env.mj_model.opt.timestep

        # TODO: Change to G1 site names
        self.feet = ["right_foot", "left_foot"]

        # Assigns initial stance and swing foot
        self.stance_foot = self.feet[1]
        self.stance_id = self.pin_model.getFrameId(self.stance_foot, pin.FrameType.BODY)
        self.swing_foot = self.feet[0]
        self.swing_id = self.pin_model.getFrameId(self.swing_foot, pin.FrameType.BODY)

        # TODO: Chance to G1 torso link
        self.torso_id = self.pin_model.getFrameId("torso", pin.FrameType.BODY)

        self.T_s = STEP_DURATION  # footstep duration in seconds
        self.dt = dt  # control timestep

        self.steps_per_phase = int(self.T_s / self.dt) # number of control ticks per footstep
        self.replan_every = max(1, int(round(REPLAN_PERIOD / self.dt)))  # control ticks between mid-step re-solves
        self.phase_counter = self.steps_per_phase # initialized to force a switch immediately (stance = left, swing = right)

        self.mpc = ALIP_MPC(self.T_s, H=H, dt_control=dt)

        # Robot Trajectory Planners
        self.swing_planner = SwingTrajectory(clearance=0.1)
        self.torso_yaw_planner = TorsoYawTrajectory(yaw_init=0.0)

        # TODO: Update to modify command velocity to keep contacts in correct position/direction
        self.cmd_lin_vel = np.array([0.5, 0.0])  # [forward, lateral] command velocity, body (stance foot) frame
        self.cmd_yaw_rate = 0.0  # yaw rate command (rad/s), used at each touchdown

        # Planned external contacts from manipulation: [(point (3,), force ON the robot (3,)), ...], world
        self.ext_contacts = []

        self.final_swing_target = None
        self.swing_target = None
        self.com_pos = None

    # --- inputs ---
    def set_command(self, lin_vel=None, yaw_rate=None):
        '''Walking command: [forward, lateral] (m/s, stance foot frame) and yaw rate (rad/s). None keeps the current value.'''
        if lin_vel is not None:
            self.cmd_lin_vel = np.asarray(lin_vel, dtype=float)
        if yaw_rate is not None:
            self.cmd_yaw_rate = float(yaw_rate)

    def set_external_contacts(self, contacts):
        '''Planned hand contacts [(point (3,), force ON the robot (3,)), ...], world frame. Empty = none.'''
        self.ext_contacts = list(contacts)

    @property
    def heading(self):
        '''Robot heading (rad): the planner's landing heading, not the torso yaw (which sways with the gait).'''
        return self.swing_planner.target_yaw

    # --- helpers ---
    def get_push_torque(self):
        '''
        Planned external-contact torque about the stance foot, stance foot frame, [tau_x, tau_y] for
        the ALIP-MPC: sum_h (c_h - p_stance) x f_h. Uses self.R_stance_yaw, so call after
        get_ALIP_state(). Returns None when there are no contacts.
        '''
        if not self.ext_contacts:
            return None
        p_st = self.get_foot_pos(self.stance_foot)
        tau = np.zeros(3)
        for c_w, f in self.ext_contacts:
            tau += np.cross(c_w - p_st, f)
        return (self.R_stance_yaw.T @ tau)[:2]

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
                                  tau_ext=self.get_push_torque())  # planned hand-force torque
        u = self.R_stance_yaw @ np.array([u_st[0], u_st[1], 0.0])  # -> world frame
        self.final_swing_target = self.get_foot_pos(self.stance_foot) + u
        self.final_swing_target[2] = 0.05
        self.swing_planner.update_target(self.final_swing_target)

    # --- per tick ---
    def update(self, q, dq):
        '''
        Input: q, dq (Pinocchio data must already be updated for q)
        Output: LocomotionReference for the WBC
        '''
        swing_pos = self.get_foot_pos(self.swing_foot)

        # Detect Touchdown
        # TODO: Eventually use force sensing throught the joints to detect touch down
        past_min = self.phase_counter >= int(MIN_FRAC * self.steps_per_phase)
        past_max = self.phase_counter >= int(MAX_FRAC * self.steps_per_phase)
        touched_down = past_min and swing_pos[2] <= HEIGHT_EPS

        first_step = self.final_swing_target is None  # always plan on the first tick

        if touched_down or past_max or first_step: # TOUCHDOWN HAS OCCURED
            self.phase_counter = 0

            # the foot that was swinging has landed -> becomes new stance foot and vice versa
            self.stance_foot, self.swing_foot = self.swing_foot, self.stance_foot

            # Hold the new stance foot's heading at touchdown for the entire step
            self.stance_foot_rot_target = Rz(yaw_from_R(self.get_foot_rot(self.stance_foot)))

            # Only on impact, calculate next footstep location
            x = self.get_ALIP_state(q, dq)
            u_st = self.mpc.solve_mpc(x, self.cmd_lin_vel, self.stance_foot,
                                      tau_ext=self.get_push_torque())
            u = self.R_stance_yaw @ np.array([u_st[0], u_st[1], 0.0]) # Converted to world frame

            # Update final swing target (world frame)
            stance_pos = self.get_foot_pos(self.stance_foot)
            self.final_swing_target = stance_pos + u
            self.final_swing_target[2] = 0.05

            # Reset Trajectory Planners with new swing foot / torso targets
            self.swing_planner.reset(self.get_foot_pos(self.swing_foot), self.final_swing_target,
                                     self.get_foot_rot(self.swing_foot), self.cmd_yaw_rate) # (Initial Position , Final Position, Initial Rotation, Cmd Yaw Rate)
            self.torso_yaw_planner.reset(self.pin_data.oMf[self.torso_id].rotation, self.cmd_yaw_rate) # (Initial Rotation, Cmd Yaw Rate)

        # Re-plan from the measured state, predicted to the end of the step, so model errors
        # during the step (e.g. while turning) are corrected before touchdown.
        elif (self.phase_counter % self.replan_every == 0
              and self.phase_counter < REPLAN_FREEZE_FRAC * self.steps_per_phase): # Esures planning does not take place too late in landing phase
            self.replan(q, dq, self.phase_counter * self.dt)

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

        # Increment the step phase
        self.phase_counter += 1

        return LocomotionReference(
            swing_pos=self.swing_target,
            swing_vel=self.swing_vel_target,
            swing_rot=self.swing_foot_rot_target,
            swing_omega=self.swing_foot_ang_vel_target,
            stance_rot=self.stance_foot_rot_target,   # stance_omega defaults to zero
            torso_rot=self.torso_yaw_target,
            torso_omega=self.torso_yaw_vel_target,
        )
