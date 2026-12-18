import numpy as np
import scipy.linalg
from qpsolvers import solve_qp
import matplotlib.pyplot as plt
import pinocchio as pin
from constants import *


def make_A(m, g, z_H):
    A = np.zeros((4, 4))
    A[0, 3] = 1/(m*z_H)
    A[1, 2] = -1/(m*z_H)
    A[2, 1] = -m*g
    A[3, 0] = m*g
    return A

def make_B():
    B = np.zeros((4, 2))
    B[0, 0] = -1
    B[1, 1] = -1
    return B

def make_phi(Ad, H):
    phi = np.zeros((4*H, 4))
    for i in range(H):
        phi[4*i:4*(i+1), :] = np.linalg.matrix_power(Ad, i+1)
    return phi

def make_gamma(Ad, B, H):
    gamma = np.zeros((4*H, 2*H))
    for i in range(H):
        for j in range(i+1):
            # Propagate-then-impact: u_j lands at the END of step j, so it is
            # applied to the already-propagated state (Ad^(i-j)), not the
            # current one. Using i-j+1 here would place the foot "instantly"
            # at x0 and yield a footstep that lags the true landing state.
            gamma[4*i:4*(i+1), 2*j:2*(j+1)] = np.linalg.matrix_power(Ad, i-j) @ B
    return gamma

def make_E():
    '''External torque (tau_x, tau_y about the stance foot) enters the angular momentum rows only.'''
    E = np.zeros((4, 2))
    E[2, 0] = 1.0
    E[3, 1] = 1.0
    return E

def make_force_input(A, E, t):
    '''
    Gamma_t = int_0^t exp(A s) ds @ E (4x2): state change over t seconds from a constant external
    torque, so x(t) = exp(A t) x(0) + Gamma_t tau. Computed with the augmented matrix exponential
    (no inverse of A needed).
    '''
    M = np.zeros((6, 6))
    M[:4, :4] = A
    M[:4, 4:] = E
    return scipy.linalg.expm(M * t)[:4, 4:]

def make_Q(H, q_L):
    Q_block = np.diag([2.1, 2.1, q_L, q_L])
    return np.kron(np.eye(H), Q_block)

class ALIP_MPC:
    def __init__(self, T_s, H=10, dt_control=0.02):
        model, _, _ = pin.buildModelsFromMJCF(ROBOT_PATH)
        
        data = model.createData()

        # Determine CoM for the Model
        q0 = pin.neutral(model)
        q0[2] = 1.6  # set floating base to standing height from your MJCF
        pin.centerOfMass(model, data, q0)

        self.m = data.mass[0]
        self.g = 9.81
        self.z_H = Z_H  # CoM height above ground
        self.W = STEP_WIDTH

        # print(f"ALIP parameters: z_H={self.z_H:.2f} m")
        
        self.H = H
        self.T_s = T_s

        self.A = make_A(self.m, self.g, self.z_H)
        self.B = make_B()
        self.Ad = scipy.linalg.expm(self.A * T_s)
        self.Ad_small = scipy.linalg.expm(self.A * dt_control)
        self.phi = make_phi(self.Ad, H)
        self.gamma = make_gamma(self.Ad, self.B, H)
        self.Q = make_Q(H, q_L=1.0)

        # External (hand) torque about the stance foot: x+ = Ad x + B u + d_F, d_F = Gamma_T tau
        self.E = make_E()
        self.Gamma_T = make_force_input(self.A, self.E, T_s)
        self.Ad_inv = np.linalg.inv(self.Ad)

    def force_offset(self, tau_ext):
        '''
        Stacked state offset over the horizon from a constant external torque (stance frame).
        Row block i (state after i+1 steps) = sum_{k=0..i} Ad^(i-k) d_F, d_F = Gamma_T tau.
        '''
        d_F = self.Gamma_T @ tau_ext
        D = np.zeros(4 * self.H)
        acc = np.zeros(4)
        for i in range(self.H):
            acc = self.Ad @ acc + d_F
            D[4*i:4*(i+1)] = acc
        return D
        

    def get_bounds(self, stance_foot, u_lim=0.8, step_width_min=0.15): 
        bounds = []
        # sign for step 0: swing foot is opposite the stance foot
        swing_sign = +1 if stance_foot == "right_foot" else -1
        for i in range(self.H):
            bounds.append((-u_lim, u_lim))  # x
            sign = swing_sign * ((-1) ** i)  # alternates each step in horizon
            if sign > 0:
                bounds.append((step_width_min, u_lim))
            else:
                bounds.append((-u_lim, -step_width_min))
        return bounds

    def lateral_orbit_closed_form(self, sigma):
        '''
        Gibson et al. eq (17), lateral entries only (yc, Lx), for the
        zero-lateral-velocity periodic orbit. sigma = +1 / -1 selects stance side.
        Returns (yc_des, Lx_des) for a single step.
        '''
        ell = np.sqrt(self.g / self.z_H)
        th = np.tanh(ell * self.T_s / 2.0)
        yc_des = 0.5 * sigma * self.W
        Lx_des = 0.5 * sigma * self.m * self.z_H * ell * self.W * th
        return yc_des, Lx_des


    def make_X_ref(self, cmd_vel, stance_foot, verbose=False, tau_ext=None):
        '''
        Build the MPC reference over horizon H.
        State per step: [xc, yc, Lx, Ly].
        cmd_vel = [vx, vy]; for stepping in place pass [0, 0].
        Lateral sway alternates each step; sagittal travel rides on Ly_des.
        '''
        # sigma for the FIRST horizon block. Each block is the state just AFTER an impact, measured
        # from the NEW stance foot, so sigma is keyed to the next stance foot (+1 right, -1 left),
        # not the current one (keying it to the current one mirrors the lateral reference and
        # makes the gait drift sideways at the minimum step width).
        sigma0 = -1.0 if stance_foot == "right_foot" else +1.0

        if verbose:
            print(f"CMD VEL: {cmd_vel}")

        Ly_des = self.m * self.z_H * cmd_vel[0]          # forward command (0 for in-place)

        l = np.sqrt(self.g / self.z_H)
        xc_des = (1.0/(self.m*self.z_H*l)) * np.tanh(l*self.T_s/2.0) * Ly_des

        Lx_offset = -self.m * self.z_H * cmd_vel[1] # Offset for lateral motion

        # Constant external torque shifts the whole periodic orbit in CoM position:
        # Ly_dot = m g xc + tau_y, Lx_dot = -m g yc + tau_x  ->  the unforced ALIP holds in
        # xc + tau_y/(m g) and yc - tau_x/(m g), so the orbit moves by (-tau_y, +tau_x)/(m g)
        # (forward push: lean into the box)
        dxc, dyc = 0.0, 0.0
        if tau_ext is not None:
            dxc = -tau_ext[1] / (self.m * self.g)
            dyc = tau_ext[0] / (self.m * self.g)

        X_ref = np.zeros((4 * self.H,))
        for i in range(self.H):
            sigma = sigma0 * ((-1.0) ** i)      # flip each step across horizon
            yc_des, Lx_des = self.lateral_orbit_closed_form(sigma)
            X_ref[4 * i + 0] = xc_des + dxc
            X_ref[4 * i + 1] = yc_des + dyc
            X_ref[4 * i + 2] = Lx_des + Lx_offset
            X_ref[4 * i + 3] = Ly_des

        if verbose:
            print("ALIP DES:", X_ref[0:4], "Stance Foot:", stance_foot)
        return X_ref
    
    def step_transition(self, x_minus, u):
        # Propagate the current step first, THEN apply the footstep impact,
        # matching the propagate-then-impact model used in make_gamma.
        x_pre = self.Ad @ x_minus
        return self.impact_map(x_pre, u)

    def intra_step(self, x):
        return self.Ad_small @ x
    
    def impact_map(self, x_minus, u):
        x_plus = x_minus + (self.B @ u)
        return x_plus

    def solve_mpc(self, x0, cmd_vel, stance_foot, t_elapsed=0.0, r_reg=1e-4, verbose=False, tau_ext=None):
        '''
        x0:        measured ALIP state t_elapsed seconds into the current step (stance foot frame)
        t_elapsed: time since the last impact. phi assumes a full T_s before the first impact,
                   so x0 is back-propagated to the start of the step; phi @ x0 then equals the
                   paper's Eq. 9 prediction exp(A(T_s - t)) x(t). t_elapsed = 0 -> unchanged.
        tau_ext:   (2,) planned external torque [tau_x, tau_y] about the stance foot, stance frame
                   (e.g. from the hand push forces), held constant over the horizon. None -> 0.
        '''
        t_elapsed = float(np.clip(t_elapsed, 0.0, self.T_s))  # past T_s: impact is "now"
        tau = np.zeros(2) if tau_ext is None else np.asarray(tau_ext, dtype=float)

        if t_elapsed > 0.0:
            # With the force, the end-of-step prediction is exp(A(T-t)) x(t) + Gamma_{T-t} tau.
            # The first horizon block computes Ad x0' + Gamma_T tau, so pick the equivalent x0':
            #   x0' = exp(-A t) x(t) + Ad^-1 (Gamma_{T-t} - Gamma_T) tau
            x0 = scipy.linalg.expm(-self.A * t_elapsed) @ x0
            if np.any(tau):
                Gamma_rem = make_force_input(self.A, self.E, self.T_s - t_elapsed)
                x0 = x0 + self.Ad_inv @ (Gamma_rem - self.Gamma_T) @ tau

        X_ref = self.make_X_ref(cmd_vel, stance_foot, verbose, tau_ext=tau if np.any(tau) else None)
        b = self.phi @ x0 + self.force_offset(tau) - X_ref
        # Small input regularization. Q only penalizes (Lx, Ly), so the final
        # footstep in the horizon (which affects only the unpenalized terminal
        # CoM position) leaves P rank-deficient; the ridge makes P PD.
        R = r_reg * np.eye(2 * self.H)
        P = 2 * (self.gamma.T @ self.Q @ self.gamma + R)
        q = 2 * self.gamma.T @ self.Q @ b

        scale = np.max(np.abs(P))
        P_scaled = P / scale
        q_scaled = q / scale

        # box bounds become lb/ub arrays instead of a list of tuples
        lb = np.array([b[0] for b in self.get_bounds(stance_foot)])
        ub = np.array([b[1] for b in self.get_bounds(stance_foot)])

        U = solve_qp(P_scaled, q_scaled, lb=lb, ub=ub, solver="quadprog")
        if verbose:
            print("MPC QP solved. U:", U[:2])
        return U[:2]
    
    def run_mpc(self, cmd_vel, steps=10, n_sub=50, x0=None, tau_ext=None):
        '''
        Closed-loop rollout of the ALIP model under the MPC (no robot).
        Starts in right stance with the stance foot at (0, -W/2), on the lateral periodic orbit.
        Within each step the ALIP is integrated exactly at n_sub samples to draw the CoM curve;
        at the end of the step the MPC footstep is applied (propagate-then-impact).

        cmd_vel: [vx, vy] (m/s), stance frame (= world here, no yaw)
        x0:      initial ALIP state [xc, yc, Lx, Ly] relative to the stance foot (None -> on the
                 orbit, shifted by the torque as in make_X_ref, i.e. already pushing)
        tau_ext: (2,) constant external torque [tau_x, tau_y] about the stance foot (N m), applied
                 to the model and given to the MPC (None -> 0)
        Returns (com (N, 2) world xy, footsteps (steps+1, 2) world xy, stance foot name per footstep).
        '''
        tau = np.zeros(2) if tau_ext is None else np.asarray(tau_ext, dtype=float)
        stance_foot = "right_foot"
        p_stance = np.array([0.0, -0.5 * self.W])

        if x0 is None:
            yc_des, Lx_des = self.lateral_orbit_closed_form(+1.0)
            x0 = np.array([-tau[1] / (self.m * self.g), yc_des + tau[0] / (self.m * self.g), Lx_des, 0.0])
        x = np.asarray(x0, dtype=float)

        # exact sample-and-hold discretization with the constant torque: x+ = Ad x + Gamma tau
        Ad_sub = scipy.linalg.expm(self.A * self.T_s / n_sub)
        d_sub = make_force_input(self.A, self.E, self.T_s / n_sub) @ tau
        d_step = self.Gamma_T @ tau

        com = []
        footsteps, feet = [p_stance.copy()], [stance_foot]
        for _ in range(steps):
            u = self.solve_mpc(x, cmd_vel, stance_foot, tau_ext=tau)   # next foot, relative to the stance foot

            # continuous CoM over this step, world frame
            x_k = x.copy()
            for _ in range(n_sub):
                com.append(p_stance + x_k[:2])
                x_k = Ad_sub @ x_k + d_sub

            x = self.impact_map(self.Ad @ x + d_step, u)  # state relative to the new stance foot
            p_stance = p_stance + u
            stance_foot = "left_foot" if stance_foot == "right_foot" else "right_foot"
            footsteps.append(p_stance.copy())
            feet.append(stance_foot)

        com.append(p_stance + x[:2])
        return np.array(com), np.array(footsteps), feet

    def plot_steps(self, com, footsteps, feet, title=None, save_path=None, ax=None):
        '''
        CoM ground track and footsteps (world xy). Footsteps are numbered in landing order.
        ax: axes to draw into (None -> a new figure with its own legend).
        '''
        own_fig = ax is None
        fig, ax = plt.subplots(figsize=(9, 4)) if own_fig else (ax.figure, ax)
        ax.plot(com[:, 0], com[:, 1], color="tab:blue", linewidth=1.8, label="CoM")
        ax.plot(*com[0], "o", color="tab:blue", markersize=5)

        for side, color in (("right_foot", "tab:red"), ("left_foot", "tab:green")):
            idx = [i for i, f in enumerate(feet) if f == side]
            ax.scatter(footsteps[idx, 0], footsteps[idx, 1], marker="s", s=60, color=color,
                       label=side.replace("_", " "), zorder=3)
        for i, p in enumerate(footsteps):
            ax.annotate(str(i), p, textcoords="offset points", xytext=(6, -10), fontsize=8)

        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        if title:
            ax.set_title(title)
        if own_fig:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.4), ncol=3, frameon=False)
            fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150)
        return fig

if __name__ == "__main__":
    model = ALIP_MPC(STEP_DURATION, H=H)

    cmd_vel = [0.5, 0.0]   # [vx, vy] (m/s)
    com, footsteps, feet = model.run_mpc(cmd_vel, steps=6)

    # Same rollout with the push torque: the box pushes the hands back with F (= mu m_box g, the
    # sliding force) at hand height h, so tau = r x f about the stance foot with f = (-F, 0, 0):
    # tau_y = -h F, tau_x = 0. The orbit shifts forward by -tau_y / (m g) (lean into the box).
    F_push, h_push = BOX_MU * BOX_MASS * G, 0.90
    tau_push = np.array([0.0, -h_push * F_push])
    com_f, footsteps_f, feet_f = model.run_mpc(cmd_vel, steps=6, tau_ext=tau_push)

    # both rollouts in one figure, stacked on a shared x axis
    fig, (ax_free, ax_push) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    model.plot_steps(com, footsteps, feet, title="ALIP-MPC rollout", ax=ax_free)
    model.plot_steps(com_f, footsteps_f, feet_f, title="ALIP-MPC rollout with Push Force", ax=ax_push)
    ax_free.set_xlabel("")
    handles, labels = ax_free.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    import os
    os.makedirs("logs/plots", exist_ok=True)
    fig.savefig("logs/plots/alip_mpc_rollout.png", dpi=200)
    plt.show()



    