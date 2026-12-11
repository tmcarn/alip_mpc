import numpy as np
from constants import * 
from matplotlib import pyplot as plt

class BoxTraj:
    '''
    Uses a Cubic Hermite Spline to define a Box Trajectory that satisfies the steering 
    kinematics for the Humanoid/Box
    '''
    def __init__(self, start_pos, start_yaw, goal_pos, goal_yaw):
        k = 1.5 # constant that changes the sharpness of the curve
        L = k * np.linalg.norm(goal_pos - start_pos) 
        
        p0 = start_pos
        t0 = np.array([L * np.cos(start_yaw), L * np.sin(start_yaw)])
        p1 = goal_pos
        t1 = np.array([L * np.cos(goal_yaw), L * np.sin(goal_yaw)])

        self.a = p0
        self.b = t0
        self.c = (-3 * p0) - (2 * t0) + (3 * p1) - t1
        self.d = (2 * p0) + t0 - (2 * p1) + t1
    
    def spline(self, s):
        p_s = self.a + self.b*s + self.c*s**2 + self.d*s**3
        return p_s

if __name__ == "__main__":
    start_pos = np.zeros(2)
    start_yaw = 0.0
    goal_pos = np.ones(2) * 8
    goal_yaw = np.pi/2

    traj = BoxTraj(start_pos, start_yaw, goal_pos, goal_yaw)

    s_span = np.arange(0, 1, 0.01)

    P = np.zeros((s_span.shape[0], 2))

    for i in range(s_span.shape[0]):
        p_s = traj.spline(s_span[i])
        P[i] = p_s

    fig, ax = plt.subplots()
    ax.plot(P[:, 0], P[:, 1], label="spline")

    # endpoints and the headings they're constrained to
    ax.plot(*start_pos, "go", label="start")
    ax.plot(*goal_pos, "ro", label="goal")

    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend()
    ax.grid(True)
    plt.show()

    