import numpy as np
from constants import *
from matplotlib import pyplot as plt

class CubicHermite:
    '''
    Cubic Hermite spline p(s), s in [0, 1]: the path shape on the floor (where the box goes).
    Starts at start_pos heading start_yaw, ends at goal_pos heading goal_yaw.
    '''
    def __init__(self, start_pos, start_yaw, goal_pos, goal_yaw, k=1.5):
        L = k * np.linalg.norm(goal_pos - start_pos)  # tangent length; k changes the sharpness of the curve

        p0 = start_pos
        t0 = np.array([L * np.cos(start_yaw), L * np.sin(start_yaw)])
        p1 = goal_pos
        t1 = np.array([L * np.cos(goal_yaw), L * np.sin(goal_yaw)])

        self.a = p0
        self.b = t0
        self.c = (-3 * p0) - (2 * t0) + (3 * p1) - t1
        self.d = (2 * p0) + t0 - (2 * p1) + t1

    def pos(self, s):
        return self.a + self.b*s + self.c*s**2 + self.d*s**3

    def vel(self, s):
        return self.b + 2*self.c*s + 3*self.d*s**2

    def acc(self, s):
        return 2*self.c + 6*self.d*s


class Quintic:
    '''
    Quintic s(τ), τ in [0, 1]: the timing law (when the box gets there).
    '''
    def __init__(self, d0=0, v0=0, a0=0, d1=1, v1=0, a1=0):
        self.f = d0
        self.e = v0

        # Solve for other 4 coefficients
        A = np.array([[0, 0, 0, 2],
                      [1, 1, 1, 1],
                      [5, 4, 3, 2],
                      [20, 12, 6, 2]])
        bias = np.array([a0, d1 - self.f - self.e, v1 - self.e, a1])
        self.a, self.b, self.c, self.d = tuple(np.linalg.solve(A, bias))

    def s(self, t):
        return self.a*t**5 + self.b*t**4 + self.c*t**3 + self.d*t**2 + self.e*t + self.f

    def ds(self, t):
        return 5*self.a*t**4 + 4*self.b*t**3 + 3*self.c*t**2 + 2*self.d*t + self.e

    def dds(self, t):
        return 20*self.a*t**3 + 12*self.b*t**2 + 6*self.c*t + 2*self.d


class BoxTraj:
    '''
    Box trajectory that satisfies the steering kinematics for the Humanoid/Box:
    a cubic Hermite path p(s) followed with a quintic timing law s(t / T).
    '''
    def __init__(self, start_pos, start_yaw, goal_pos, goal_yaw):
        self.path = CubicHermite(start_pos, start_yaw, goal_pos, goal_yaw)

        # Timing law s(τ), τ = t / T: rest-to-rest quintic (smooth ramp up and ramp down)
        self.timing = Quintic(d0=0, v0=0, a0=0, d1=1, v1=0, a1=0)

        # Total time to complete the task. Over normalized time τ the box accelerates with
        #   acceleration = |p''(s) (ds/dτ)² + p'(s) d²s/dτ²| / T²
        # so pick T to make the hardest moment of the push exactly BOX_A_MAX.
        tau = np.linspace(0, 1, 501)
        peak_acc = 0.0
        for ti in tau:
            s, ds, dds = self.timing.s(ti), self.timing.ds(ti), self.timing.dds(ti)
            peak_acc = max(peak_acc, np.linalg.norm(self.path.acc(s) * ds**2 + self.path.vel(s) * dds))

        self.T = np.sqrt(peak_acc / BOX_A_MAX)

    def reference(self, t):
        '''
        Target at time t (seconds since the push started), world frame:
        pose [x, y, yaw], velocity [vx, vy, yaw_rate], acceleration [ax, ay].
        '''
        # 1. seconds -> normalized time -> where on the path, and how fast s is moving
        tau = np.clip(t / self.T, 0.0, 1.0)
        s = self.timing.s(tau)
        s_dot = self.timing.ds(tau) / self.T          # ds/dt
        s_ddot = self.timing.dds(tau) / self.T**2     # d²s/dt²

        # 2. path shape at that s
        p, dp, ddp = self.path.pos(s), self.path.vel(s), self.path.acc(s)

        # 3. combine with the chain rule
        yaw = np.arctan2(dp[1], dp[0])                                     # path direction
        yaw_rate = (dp[0]*ddp[1] - dp[1]*ddp[0]) / (dp @ dp) * s_dot       # how fast it turns
        vel = dp * s_dot                                                   # p'(s) ṡ
        acc = ddp * s_dot**2 + dp * s_ddot                                 # p''(s) ṡ² + p'(s) s̈

        return (np.array([p[0], p[1], yaw]),
                np.array([vel[0], vel[1], yaw_rate]),
                acc)


if __name__ == "__main__":
    start_pos = np.zeros(2)
    start_yaw = 0.0
    goal_pos = np.ones(2) * 8
    goal_yaw = np.pi/2

    traj = BoxTraj(start_pos, start_yaw, goal_pos, goal_yaw)

    s_span = np.linspace(0, 1, 101)

    P = np.zeros((s_span.shape[0], 2))
    V = np.zeros(s_span.shape[0])

    for i in range(s_span.shape[0]):
        P[i] = traj.path.pos(s_span[i])
        V[i] = np.linalg.norm(traj.path.vel(s_span[i]))

    # actual target speed and acceleration over time (path + quintic timing)
    t_span = np.linspace(0, traj.T, 500)
    refs = [traj.reference(t) for t in t_span]
    speed = np.array([np.linalg.norm(vel[:2]) for _, vel, _ in refs])
    accel = np.array([np.linalg.norm(acc) for _, _, acc in refs])

    fig, (ax, ax_sp, ax_acc) = plt.subplots(1, 3, figsize=(15, 5))
    ax.plot(P[:, 0], P[:, 1], label="spline")

    ax_sp.plot(t_span, speed)
    ax_sp.set_xlabel("t [s]")
    ax_sp.set_ylabel("speed [m/s]")
    ax_sp.set_title(f"speed vs time (T = {traj.T:.1f} s)")
    ax_sp.grid(True)

    ax_acc.plot(t_span, accel, label="|target acceleration|")
    ax_acc.axhline(BOX_A_MAX, color="r", linestyle="--", label="BOX_A_MAX")
    ax_acc.set_xlabel("t [s]")
    ax_acc.set_ylabel("acceleration [m/s²]")
    ax_acc.set_title("acceleration vs time")
    ax_acc.legend()
    ax_acc.grid(True)

    # endpoints and the headings they're constrained to
    ax.plot(*start_pos, "go", label="start")
    ax.plot(*goal_pos, "ro", label="goal")

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend()
    ax.grid(True)
    plt.show()
