import numpy as np
from dataclasses import dataclass

from constants import *
from env import BipedEnv

from boxtraj import BoxTraj
from intention import HANDS, quat_wxyz_to_R
from push import PushForceController
from object_impedence import ObjectImpedance, GraspForceDistribution
from wbc import ManipulationReference


@dataclass
class BoxState:
    '''Box state at one tick, world frame.'''
    pos: np.ndarray      # (3,)   box center position
    R: np.ndarray        # (3, 3) box -> world rotation
    vel: np.ndarray      # (3,)   linear velocity
    omega: np.ndarray    # (3,)   angular velocity (world frame)
    pose2d: np.ndarray   # (3,)   planar pose (x, y, yaw)
    vel2d: np.ndarray    # (3,)   planar velocity (dx, dy, omega_z)


class PushController:
    '''
    Box pushing: object impedance (desired box wrench) -> grasp-map split over the hands ->
    per-hand depth loop that realizes those forces with position-controlled hands.

    Each tick, update(f_meas) returns
        ManipulationReference   hand positions, velocities, forces for the WBC
        contacts                [(point, force ON the robot), ...] for the ALIP-MPC

    The helper methods take what they need as arguments and return their result. The only state
    kept between ticks is the trajectory clock and the push-force depth loop (self.push).
    The attributes set at the end of update() are the last tick's values, kept for logging.
    '''
    def __init__(self, env:BipedEnv, box_goal_pos, box_goal_vel):
        '''
        env:          MuJoCo environment (timestep, sim time, box state)
        box_goal_pos: desired box pose (x, y, yaw), world frame
        box_goal_vel: desired box velocity (dx, dy, omega) at the goal, world frame
        '''
        self.env = env
        dt = env.mj_model.opt.timestep

        # Box Trajectory Planner: from the box's current pose to the goal
        box = self.get_box_state()
        self.box_planner = BoxTraj(box.pose2d, box.vel2d, box_goal_pos, box_goal_vel)

        # Trajectory clock: starts when a hand first engages the box (the robot walks up to it
        # first, and the reference must not run off before the box can be pushed)
        self.t_push0 = None   # sim time the push started

        self.object_impedance = ObjectImpedance()
        self.grasp = GraspForceDistribution()   # converts box wrench to hand forces

        # Hand targets fixed to the box: contact points in the BOX frame (HANDS order), set with
        # set_hand_contacts(), pressed push_depth into the face along the inward normal
        self.hand_contacts_obj = None    # (2, 3) contact points, box frame
        self.hand_normals_obj = None     # (2, 3) outward face normals, box frame
        self.hand_vel_ff = True          # feed the box's velocity forward (False -> v_des = 0, hands lag)

        # Planned push force; sets each hand's depth inside the face (normal-force admittance).
        # With use_grasp_forces, the grasp-map split of w_des is each hand's set-point (depth loop,
        # WBC, MPC); False goes back to the open-loop equal split F_des/2.
        self.push = PushForceController(dt, BOX_MASS, BOX_MU)
        self.use_grasp_forces = True

        # Walking speed coupling (see walking_command): the robot moves with the box reference and
        # holds its torso gap_des behind the pushed face
        self.gap_des = 0.30       # m, torso -> pushed face along the push direction (hands engaged at ~0.33 m)
        self.k_gap = 1.0          # 1/s, walking speed per metre of gap error
        self.v_walk_max = 0.5     # m/s, forward speed limit
        self.v_walk_back = 0.2    # m/s, backward speed limit
        self.v_walk_lat = 0.2     # m/s, lateral speed limit

        # last tick's values, for logging only (set at the end of update())
        self.box = box
        self.t_push = 0.0
        self.box_subgoal, self.box_vel_subgoal, self.box_acc_subgoal = self.box_planner.reference(0.0)
        self.w_des = np.zeros(3)
        self.hand_f_imp = np.zeros(len(HANDS))
        self.hand_ref = None
        self.gap = 0.0

    # --- setup ---
    def set_hand_contacts(self, points_obj, normals_obj):
        '''Contact points and outward normals (each (2, 3), HANDS order) in the box frame.'''
        self.hand_contacts_obj = np.asarray(points_obj, dtype=float)
        self.hand_normals_obj = np.asarray(normals_obj, dtype=float)

    # --- box state and geometry ---
    def get_box_state(self):
        '''Read the box state from the sim. Returns a BoxState.'''
        pos, quat, vel, omega_local = self.env.get_box_state()
        R = quat_wxyz_to_R(quat)
        pose2d, vel2d = self.env.get_box_state_2d()
        # MuJoCo free joint: linear vel is world frame, angular vel is LOCAL (box) frame
        return BoxState(pos=pos, R=R, vel=vel, omega=R @ omega_local, pose2d=pose2d, vel2d=vel2d)

    def push_direction(self, box:BoxState):
        '''Push direction d in the world xy plane: mean inward normal of the pushed face (= -n).'''
        return -np.mean(self.hand_normals_obj @ box.R.T, axis=0)[:2]

    def hand_normals_world(self, box:BoxState):
        '''{hand: outward box face normal at its contact (3,), world frame}.'''
        return {h: box.R @ self.hand_normals_obj[i] for i, h in enumerate(HANDS)}

    # --- box reference ---
    def trajectory_time(self, t):
        '''
        Time along the box trajectory (s) at sim time t. The clock starts at the first hand
        engagement; until then it returns 0 (the reference holds the start pose).
        '''
        if self.t_push0 is None and any(self.push.engaged.values()):
            self.t_push0 = t
        return 0.0 if self.t_push0 is None else t - self.t_push0

    # --- object impedance and force distribution ---
    def compute_box_wrench(self, box:BoxState, pose_ref, vel_ref):
        '''
        Object-level impedance: desired planar wrench on the box, world frame,
            w_des = -K (x_b - x_ref) - D (xd_b - xd_ref) + w_fric
        pose_ref: (x, y, heading), vel_ref: (vx, vy, yaw rate), from the box trajectory.
        Returns w_des (3,) = (Fx, Fy, Mz).
        '''
        x_err = box.pose2d - pose_ref                 # box - reference
        # heading row: push direction vs. the path direction at the reference
        push_dir = self.push_direction(box)   # into the pushed face, world xy
        x_err[2] = ObjectImpedance.wrap(np.arctan2(push_dir[1], push_dir[0]) - pose_ref[2])
        xd_err = box.vel2d - vel_ref
        w_fric = self.object_impedance.compute_friction_wrench(box.vel2d, x_err, BOX_MU)
        return self.object_impedance.compute_desired_wrench(x_err, xd_err, w_fric)

    def compute_hand_forces(self, box:BoxState, w_des, active=None):
        '''
        Split w_des over the hands with the grasp map (push-only, HAND_F_MIN..HAND_F_MAX per hand).
        active: hands allowed to push; None = all (what they WOULD push if on the box).
        Returns the push force magnitude per hand (N,), HANDS order.
        '''
        r = self.hand_contacts_obj @ box.R.T    # box center -> contact, world frame
        n = self.hand_normals_obj @ box.R.T     # outward normals, world frame
        return self.grasp.distribute(w_des, r, n, active)

    def update_push_force(self, box:BoxState, hand_forces, f_meas):
        '''
        Track the planned push force: adjust each hand's depth from its measured contact force.
        hand_forces: per-hand set-point (N,), HANDS order (used when use_grasp_forces);
                     otherwise the open-loop equal split F_des/2.
        f_meas:      {hand: measured contact force ON the robot (3,), world frame}
        Returns {hand: target depth inside the face (m)}.
        '''
        if self.use_grasp_forces:
            self.push.set_hand_forces({h: hand_forces[i] for i, h in enumerate(HANDS)})
        else:
            self.push.set_hand_forces(None)
        return self.push.update(f_meas, self.hand_normals_world(box))

    def planned_hand_forces(self, box:BoxState):
        '''{hand: planned force ON the robot (3,), world frame, or None if that hand isn't engaged}.'''
        return self.push.planned_hand_forces(self.hand_normals_world(box))

    def box_wrench_from_hand_forces(self, box:BoxState, forces_on_robot):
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
            r = box.R @ self.hand_contacts_obj[i]   # box center -> contact, world frame
            w += np.array([f_box[0], f_box[1], r[0] * f_box[1] - r[1] * f_box[0]])
        return w

    def hand_reference(self, box:BoxState, depth):
        '''
        Hand targets attached to the box: p = p_box + R_box @ (c - depth * n), so they move and rotate
        with the box. depth: {hand: depth inside the face (m)}, from the push force loop.
        Velocity of a point rigidly attached to the box: v = v_box + w_box x (p - p_box).
        Returns {hand: (pos (3,), vel (3,) or None)}, world frame.
        '''
        refs = {}
        for i, hand in enumerate(HANDS):
            p_obj = self.hand_contacts_obj[i] - depth[hand] * self.hand_normals_obj[i]  # inside the face
            r = box.R @ p_obj                       # box center -> target, world frame
            pos = box.pos + r
            vel = box.vel + np.cross(box.omega, r) if self.hand_vel_ff else None
            refs[hand] = (pos, vel)
        return refs

    def planned_contacts(self, box:BoxState, hand_force):
        '''
        Planned hand contacts for the ALIP-MPC: [(contact point (3,), force ON the robot (3,)), ...],
        world frame, engaged hands only (empty list when none is on the box).
        hand_force: {hand: planned force ON the robot or None}, from planned_hand_forces().
        '''
        contacts = []
        for i, h in enumerate(HANDS):
            if hand_force[h] is None:
                continue
            c_w = box.pos + box.R @ self.hand_contacts_obj[i]
            contacts.append((c_w, hand_force[h]))
        return contacts

    def walking_command(self, box:BoxState, vel_ref, torso_pos, robot_heading):
        '''
        Walking speed that moves the robot with the box and holds its torso gap_des behind the
        pushed face:
            v_world = v_ref + k_gap (gap - gap_des) d
        d:   unit push direction (into the face)
        gap: distance from the torso to the pushed face along d
        Before the push starts v_ref = 0, so the gap term alone walks the robot up to the box;
        if the robot gets too close it slows down (or backs up) instead of shoving the box.

        vel_ref:       box reference velocity (vx, vy, yaw rate), world frame
        torso_pos:     torso position (3,), world frame
        robot_heading: robot yaw (rad), the frame the walking command is expressed in
        Returns ([forward, lateral] speed in the robot frame (m/s), gap (m)).
        '''
        d = self.push_direction(box)
        d = d / np.linalg.norm(d)
        contacts_w = box.pos + self.hand_contacts_obj @ box.R.T      # contact points on the face, world
        face_xy = np.mean(contacts_w[:, :2], axis=0)
        gap = float(d @ (face_xy - torso_pos[:2]))

        v_world = vel_ref[:2] + self.k_gap * (gap - self.gap_des) * d

        # world -> robot frame (yaw only)
        c, s = np.cos(robot_heading), np.sin(robot_heading)
        v_robot = np.array([c * v_world[0] + s * v_world[1],
                            -s * v_world[0] + c * v_world[1]])
        v_robot[0] = np.clip(v_robot[0], -self.v_walk_back, self.v_walk_max)
        v_robot[1] = np.clip(v_robot[1], -self.v_walk_lat, self.v_walk_lat)
        return v_robot, gap

    # --- per tick ---
    def update(self, f_meas, torso_pos, robot_heading):
        '''
        f_meas:        {hand: measured contact force ON the robot (3,), world frame}; only used to
                       track the planned push force, never as the planned value.
        torso_pos:     torso position (3,), world frame (for the walking speed coupling)
        robot_heading: robot yaw (rad), frame of the walking command
        Returns (ManipulationReference for the WBC, planned contacts for the ALIP-MPC,
                 walking command [forward, lateral] (m/s, robot frame)).
        '''
        box = self.get_box_state()

        # where the box should be now, from the box trajectory
        t_push = self.trajectory_time(self.env.mj_data.time)
        pose_ref, vel_ref, acc_ref = self.box_planner.reference(t_push)

        w_des = self.compute_box_wrench(box, pose_ref, vel_ref)        # object impedance
        hand_f = self.compute_hand_forces(box, w_des)                  # grasp-map split per hand
        depth = self.update_push_force(box, hand_f, f_meas)            # depth loop toward the set-points

        hand_ref = self.hand_reference(box, depth)       # hands on the box contact points, moving with the box
        hand_force = self.planned_hand_forces(box)       # planned (not measured) force, only while engaged
        contacts = self.planned_contacts(box, hand_force)

        walk_cmd, gap = self.walking_command(box, vel_ref, torso_pos, robot_heading)

        # last tick's values, for logging only
        self.box, self.t_push = box, t_push
        self.box_subgoal, self.box_vel_subgoal, self.box_acc_subgoal = pose_ref, vel_ref, acc_ref
        self.w_des, self.hand_f_imp, self.hand_ref = w_des, hand_f, hand_ref
        self.gap = gap

        manip_ref = ManipulationReference(
            right_hand_pos=hand_ref["right_hand"][0],
            right_hand_vel=hand_ref["right_hand"][1],
            right_hand_force=hand_force["right_hand"],
            left_hand_pos=hand_ref["left_hand"][0],
            left_hand_vel=hand_ref["left_hand"][1],
            left_hand_force=hand_force["left_hand"],
        )
        return manip_ref, contacts, walk_cmd
