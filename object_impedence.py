import numpy as np
from scipy.optimize import lsq_linear

from constants import *

class ObjectImpedance:
    def __init__(self):
        self.mass = BOX_MASS_EST
        self.inertia = BOX_INERTIA_EST
        self.damping_ratio = BOX_DAMPING_RATIO
        self.natural_frequency = BOX_NATURAL_FREQUENCY

        self.M = np.array([[self.mass, 0, 0], [0, self.mass, 0], [0, 0, self.inertia]]) # mass matrix

        self.K = self.natural_frequency**2 * self.M # stiffness matrix
        self.D = 2 * self.damping_ratio * self.natural_frequency * self.M # damping matrix

        # Position error clip: far from the subgoal the spring force is capped at K e_max, so the box
        # cruises at v = K e_max / D = BOX_V_MAX instead of being shoved with a force ~ distance.
        self.e_max = self.D[0, 0] * BOX_V_MAX / self.K[0, 0]   # m

        # last computed terms, kept for logging
        self.w_spring = np.zeros(3)
        self.w_damper = np.zeros(3)
        self.w_fric = np.zeros(3)

        # steering blend, kept for logging
        self.r_blend = BOX_R_BLEND
        self.e_steer = 0.0
        self.e_goal = 0.0
        self.e_psi = 0.0
        self.blend = 0.0

    @staticmethod
    def wrap(a):
        return np.arctan2(np.sin(a), np.cos(a))

    def blended_heading_error(self, pose2d, subgoal, push_dir):
        """
        Heading error for the yaw row of the impedance. The hands cannot push the box sideways
        (grasp map rank 2), so a lateral error is removed like a car does it: point the push
        direction at the subgoal and drive. Near the subgoal the bearing is ill-defined (and flips
        by 180 deg on overshoot), so blend over to the goal yaw:
            e_steer = angle(d) - atan2(subgoal - box)        steer the push direction at the subgoal
                                                              (folded to +-90 deg if the subgoal is behind)
            e_goal  = psi_box - psi_goal                      final heading
            b       = clip(dist / r_blend, 0, 1)
            e_psi   = b e_steer + (1 - b) e_goal              (actual - desired, like x_error)

        Parameters:
        pose2d (np.array):   box pose [x, y, psi], world frame
        subgoal (np.array):  subgoal [x, y, psi], world frame
        push_dir (np.array): push direction d in the world xy plane (into the pushed face, = -n)

        Returns:
        float: blended heading error e_psi (rad)
        """
        delta = subgoal[:2] - pose2d[:2]
        dist = np.linalg.norm(delta)
        self.e_goal = self.wrap(pose2d[2] - subgoal[2])
        if dist > 1e-6:
            bearing = np.arctan2(delta[1], delta[0])
            e = self.wrap(np.arctan2(push_dir[1], push_dir[0]) - bearing)
            # Subgoal behind the push face (|e| > 90 deg, e.g. after an overshoot): pushing can't reach
            # it, and the raw error would ask for a ~180 deg spin. Align the push axis instead.
            if abs(e) > np.pi / 2:
                e = self.wrap(e + np.pi)
            self.e_steer = e
        else:
            self.e_steer = 0.0
        self.blend = float(np.clip(dist / self.r_blend, 0.0, 1.0))
        self.e_psi = self.blend * self.e_steer + (1.0 - self.blend) * self.e_goal
        return self.e_psi

    def compute_friction_wrench(self, vel2d, x_error, mu):
        """
        Feed-forward that cancels the expected floor friction: mu * m * g along the direction the
        box SHOULD move (toward the subgoal, -x_error). Not along the measured velocity: the box
        sways sideways with the robot's gait, which would swing this 39 N term by ~±25 deg every
        step. Inside e_max of the subgoal it tapers linearly to 0, so it does not flip by
        2 mu m g when the error crosses zero; the spring and floor friction stop the box there.
        Yaw friction is left at 0 for now.

        Parameters:
        vel2d (np.array): Box velocity [vx, vy, omega], world frame (unused; kept for the interface)
        x_error (np.array): Position error [x, y, theta], box - subgoal
        mu (float): Estimated box-floor friction coefficient

        Returns:
        np.array: Estimated friction wrench to add [fx, fy, 0]
        """
        dist = np.linalg.norm(x_error[:2])
        if dist < 1e-6:
            return np.zeros(3)
        d = -x_error[:2] / dist                      # unit vector toward the subgoal
        F = mu * self.mass * G * min(1.0, dist / self.e_max)
        return np.array([F * d[0], F * d[1], 0.0])

    def compute_desired_wrench(self, x_error, xd_error, w_fric_est):
        """
        Compute the desired wrench based on position and velocity errors and estimated friction.

        Parameters:
        x_error (np.array): Position error vector [x_error, y_error, theta_error]
        xd_error (np.array): Velocity error vector [xd_error, yd_error, omega_error]
        w_fric_est (np.array): Estimated friction wrench vector [fx_fric, fy_fric, tau_fric]

        Returns:
        np.array: Desired wrench vector [fx_des, fy_des, tau_des]
        """
        x_error = np.array(x_error, dtype=float)
        dist = np.linalg.norm(x_error[:2])
        if dist > self.e_max:                       # shorten the xy error, keep its direction
            x_error[:2] *= self.e_max / dist
        self.w_spring = -(self.K @ x_error)
        self.w_damper = -(self.D @ xd_error)
        self.w_fric = np.asarray(w_fric_est, dtype=float)
        w_des = self.w_spring + self.w_damper + self.w_fric
        return w_des


class GraspForceDistribution:
    '''
    Distribute a desired planar box wrench w_des = (Fx, Fy, Mz) over the hand contacts with the
    grasp map, under unilateral (push-only) contacts.

    Each hand pushes along its inward normal d_h = -n_h with magnitude f_h, so the force it puts on
    the box is f_h * d_h at lever arm r_h (box center -> contact). The planar grasp map G (3 x N)
    has one column per hand:
        G[:, h] = [d_hx, d_hy, r_hx * d_hy - r_hy * d_hx]        so  w = G f
    and the hand forces solve the bounded least-squares problem
        min_f  || W^1/2 (G f - w_des) ||^2 + reg ||f||^2     s.t.  f_min <= f_h <= f_max.
    With both hands on one face, G has rank 2 (no sideways force), so the sideways part of w_des
    is simply not produced; it shows up in w_residual.
    '''
    def __init__(self, f_min=HAND_F_MIN, f_max=HAND_F_MAX, moment_lever=0.5, reg=1e-4):
        '''
        f_min, f_max:  per-hand push force bounds (N); f_min > 0 keeps engaged hands on the box
        moment_lever:  length (m) that converts a moment error to a force error in the cost,
                       W = diag(1, 1, 1 / moment_lever^2). Larger -> moment matters less.
        reg:           small penalty on |f|^2, picks the smallest forces when several fit
        '''
        self.f_min, self.f_max = f_min, f_max
        self.W_sqrt = np.diag([1.0, 1.0, 1.0 / moment_lever])
        self.reg = reg

        # last solve, kept for logging
        self.G = np.zeros((3, 0))
        self.f = np.zeros(0)
        self.w_achieved = np.zeros(3)   # G f: the wrench the hands actually produce on the box
        self.w_residual = np.zeros(3)   # w_des - G f: the part that could not be produced
        self.saturated = False          # True if a force bound is active

    @staticmethod
    def grasp_matrix(r, n):
        '''
        r: (N, 3) box center -> contact points, world frame
        n: (N, 3) outward face normals at the contacts, world frame
        Returns the planar grasp map G (3, N) for push-only contacts (force along d = -n).
        '''
        r, d = np.asarray(r, dtype=float), -np.asarray(n, dtype=float)
        return np.vstack([d[:, 0], d[:, 1], r[:, 0] * d[:, 1] - r[:, 1] * d[:, 0]])

    def distribute(self, w_des, r, n, active=None):
        '''
        w_des:  (3,) desired wrench on the box (Fx, Fy, Mz), world frame
        r, n:   (N, 3) lever arms and outward normals per hand, world frame (HANDS order)
        active: (N,) bool, hands allowed to push (e.g. engaged); inactive hands get f = 0
        Returns f (N,): push force magnitude per hand (N, >= 0).
        '''
        N = len(r)
        active = np.ones(N, dtype=bool) if active is None else np.asarray(active, dtype=bool)
        G_all = self.grasp_matrix(r, n)
        f = np.zeros(N)

        if active.any():
            G = G_all[:, active]
            m = G.shape[1]
            A = np.vstack([self.W_sqrt @ G, np.sqrt(self.reg) * np.eye(m)])
            b = np.concatenate([self.W_sqrt @ w_des, np.zeros(m)])

            # fast path: unconstrained solution already inside the bounds
            f_act = np.linalg.lstsq(A, b, rcond=None)[0]
            self.saturated = bool(np.any(f_act < self.f_min) or np.any(f_act > self.f_max))
            if self.saturated:
                f_act = lsq_linear(A, b, bounds=(self.f_min, self.f_max), method="bvls").x
            f[active] = f_act

        self.G, self.f = G_all, f
        self.w_achieved = G_all @ f
        self.w_residual = np.asarray(w_des, dtype=float) - self.w_achieved
        return f

    @staticmethod
    def forces_on_robot(f, n):
        '''Reaction force ON the robot per hand, (N, 3) world frame: the box pushes back along +n.'''
        return np.asarray(f)[:, None] * np.asarray(n, dtype=float)
