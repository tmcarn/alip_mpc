# ALIP-MPC Humanoid: Walking and Box Pushing

A walking controller for a simulated humanoid (MuJoCo), built from scratch.
The robot can walk in any direction, turn, and push a box with both hands.

![Walking Demo](media/ALIP_MPC.gif)

## How it works (big picture)

Every control tick (1 ms) the controller does three things:

1. **Decide where to step.** The *ALIP-MPC* models the robot as an inverted pendulum
   and picks the next footstep so the robot keeps its balance and walks at the commanded speed.
2. **Make smooth paths.** The *trajectory generators* turn that footstep into a smooth
   path for the swing foot, and turn the yaw command into a smooth heading for the torso and feet.
3. **Turn goals into motor torques.** The *whole-body controller (WBC)* solves a small
   optimization that tracks all the goals at once (swing foot, torso, CoM height, hands)
   while respecting physics, foot friction and motor limits.

`run.py` ties these together and switches the stance foot after every step.

## Files

| File | What it does |
|------|--------------|
| `run.py`       | Main loop: reads the sim, runs the controllers, steps the sim |
| `alip_mpc.py`  | Footstep planner (ALIP model + MPC) |
| `swingtraj.py` | Swing foot path (position and yaw) |
| `torsotraj.py` | Torso heading (yaw) path for turning |
| `wbc.py`       | Whole-body controller: goals → joint torques |
| `intention.py` | Box geometry and where the hands should touch the box |
| `push.py`      | Push force planning and hand force tracking |
| `env.py`       | MuJoCo wrapper (robot state, box state, hand contact forces) |
| `constants.py` | Shared settings (step time, CoM height, box estimates, ...) |
| `debug_viz.py` | Debug markers in the viewer |
| `logger.py`    | Records data during a run |
| `plot_log.py`  | Plots a saved run log |
| `xml_files/`   | Robot, box and scene models |

## Setup and run

```bash
pip install -r requirements.txt
mjpython run.py     # mjpython is needed for the viewer on macOS
```

Change the walking command in `run.py` (`cmd_lin_vel` = forward/sideways speed,
`cmd_yaw_rate` = turning speed).

### Logs, plots and videos
Each run saves its data when it ends (close the viewer or press Ctrl+C):
- `logs/run.npz`: foot forces, hand forces, box velocity and box tracking error (every 10 ms)
- `logs/run_sagittal.mp4`, `logs/run_top_down.mp4`: videos from the two fixed cameras
  (turn off with `RECORD = False` in `run.py`)

Make the plots from the last run:

```bash
python plot_log.py                       # show the plots (default file: logs/run.npz)
python plot_log.py logs/run.npz --save   # also save them as PNGs in logs/
```

To update the plots, run the sim again, then rerun `plot_log.py`. Each run overwrites `logs/run.*`;
change `LOG_PATH` in `run.py` to keep an old run.

## Walking

### The ALIP model
The robot is treated as a point mass at constant height `z_H` balancing on the stance foot.
The state is the CoM position relative to the stance foot and the angular momentum about the foot:

```
x = [x_c, y_c, L_x, L_y]

ẋ_c =  L_y / (m z_H)        L̇_y =  m g x_c
ẏ_c = −L_x / (m z_H)        L̇_x = −m g y_c
```

Over one step of length `T_s` this becomes `x_end = A_d x_start` with `A_d = exp(A T_s)`.
When the foot lands at offset `u = [u_x, u_y]` from the old stance foot, the CoM position is
re-measured from the new foot:

```
x⁺ = x⁻ + B u,   B = [−I; 0]       (L is unchanged at impact)
```

### Footstep MPC
Plan `H = 4` steps ahead, use only the first one:

```
min_U  Σ_k ‖x_k − x_ref,k‖²_Q + r ‖U‖²      x_{k+1} = A_d x_k + B u_k
s.t.   step bounds (min step width, max reach)
```

The reference `x_ref` is the periodic walking orbit for the commanded speed:
- forward: `L_y,des = m z_H v_x`
- sideways sway: `y_c,des = ±W/2`, `L_x,des = ±½ m z_H ℓ W tanh(ℓ T_s/2)` with `ℓ = √(g/z_H)`, sign flips every step
- sideways walking: an offset `−m z_H v_y` on `L_x`

### Replanning mid-step
The MPC re-solves every 4 ms during the step (stopping at 85% of the step), so mistakes are
corrected before the foot lands. The measured state at time `t` is predicted to the end of the step:

```
x(T_s) = exp(A (T_s − t)) x(t)
```

### Robot's own frame
The MPC works in the stance foot's frame (x = forward, y = left), so "walk forward" means forward
for the robot, not for the world. With `R` the stance foot's yaw rotation:

```
in:   [x_c, y_c] = Rᵀ r,   [L_x, L_y] = Rᵀ L
out:  u_world = R u
```

### Turning
Each step the heading advances by `Δψ = ψ̇_cmd T_s`.
- **Torso:** ends each step halfway to the new heading, `ψ_torso → ψ_stance + ½ Δψ` (linear ramp).
- **Swing foot:** lands at the new heading, `ψ_foot → ψ_prev + Δψ` (cosine blend, so it lands with zero yaw speed).

### Whole-body controller
Solves for joint accelerations `q̈` and the stance foot force `λ`:

```
min   Σ_tasks w_i ‖J_i q̈ + J̇_i q̇ − a_i,des‖²       a_des = Kp (target − actual) + Kd (v_target − v)
s.t.  floating-base dynamics:   M q̈ + h = Sᵀτ + J_stᵀ λ + J_handᵀ f_hand
      stance foot doesn't move:  J_st q̈ + J̇_st q̇ = 0
      friction pyramid on λ, torque limits on τ
```

Tasks: swing foot position and orientation, torso orientation, CoM height, hand positions,
arm posture. The torques are then `τ = M q̈ + h − J_stᵀ λ − J_handᵀ f_hand`.

## Box pushing

### What works now
1. **Hand targets on the box.** Both hands are placed on the box face opposite the push
   direction, at the same height, centered so a straight push does not spin the box.
   The targets are stored in the box's frame (`c_h`, normal `n_h`), so they move and turn with the box:
   ```
   p_hand,des = p_box + R_box (c_h − depth · n_h)
   v_hand,des = v_box + ω_box × (p_hand,des − p_box)
   ```
2. **Planned push force.** The force needed to slide the box, using our *estimates* of the box
   (`BOX_MASS_EST`, `BOX_MU_EST` in `constants.py`). This one planned number is used everywhere
   below, instead of a noisy measurement:
   ```
   F_des = μ m_box g + m_box a_des        (split equally: F_des/2 per hand)
   ```
3. **Hands apply that force.** The hands are position controlled, so to push harder they aim
   slightly *inside* the box face. A small PI loop adjusts how deep, until the measured normal
   force matches the planned one:
   ```
   e = F_planned − F_measured
   depth = F_planned / K_est + k_p e + ∫ k_i e dt        (clamped to 0–6 cm)
   ```
   The measured force is only used for this check and to detect contact (a hand "engages" once
   it feels half its planned force, and releases after 0.3 s without force).
4. **WBC knows about the push.** The force on the robot from the box, `f_hand = +n · F_planned`,
   is added to the dynamics (see the WBC equations above), so the WBC isn't surprised by the box
   pushing back.
5. **MPC knows about the push.** The push creates a torque about the stance foot:
   ```
   τ = Σ_h (c_h − p_stance) × f_h       (only the x, y parts, in the stance frame)
   ```
   It enters the angular momentum equations, so each step gets a constant extra term:
   ```
   ẋ = A x + E τ        →     x⁺ = A_d x + B u + d_F,    d_F = ∫₀^{T_s} e^{As} ds · E τ
   ```
   It also shifts the walking orbit, so the robot leans into the box:
   ```
   Δx_c = −τ_y / (m g),   Δy_c = τ_x / (m g)        (forward push of force F at height h: Δx_c = h F / (m g))
   ```

### Next: box pose controller (to do)
Goal: push the box to a target position **and** heading, and make the robot walk along with it.

The hands can only push *into* the face, so they can make two things:
- a **forward force** (both hands push), and
- a **turning force** (one hand pushes harder than the other).

They can't push the box sideways. So the box is steered like a car:

1. **Steer.** Far from the goal, turn the box so its pushing direction `d` points at the goal.
   Close to the goal, switch to turning it to the goal heading:
   ```
   e_steer = angle(d) − angle(p_goal − p_box)
   e_goal  = ψ_box − ψ_goal
   e_ψ     = b e_steer + (1 − b) e_goal,     b = clip(distance / r_blend, 0, 1)
   ```
2. **Object-level impedance (spring-damper on the box).** Pretend the box is tied to its
   subgoal by a virtual spring and damper (Wimböck et al., *Comparison of object-level grasp
   controllers*, IJRR 2012). The spring pulls harder the further the box is from the
   subgoal, and the damper resists box motion so it doesn't overshoot. Their sum is the
   **wrench** (force + turning moment) the box should feel. The box pose is planar,
   `x_b = (x, y, ψ)`, so the wrench is `w = (F_x, F_y, M_z)`:
   ```
   w_des = K_b (x_sg − x_b) − D_b ẋ_b + w_fr          K_b, D_b: 3×3, usually diagonal
   ```
   - **Spring `K_b (x_sg − x_b)`:** "how far away is it?" One stiffness for position (N/m)
     and one for heading (N·m/rad). For the heading row, use the blended error `e_ψ` from
     step 1 instead of `ψ_sg − ψ`, so the box first turns toward the goal and only lines up
     with the goal heading near the end. Clip the position error (e.g. to 0.1 m) so a
     far-away subgoal doesn't produce a huge force and the box speed stays bounded.
   - **Damper `−D_b ẋ_b`:** "how fast is it moving?" It brakes the box. Without it the box
     would oscillate around the subgoal (in practice, slide past it).
   - **Friction feed-forward `w_fr`:** the floor friction (`μ m g ≈ 39 N` with the current
     box) is much bigger than the spring force for small errors. Without help, the box would
     stop short of the goal, wherever the spring force drops below static friction. So add
     the expected friction `μ̂ m̂ g` along the direction the box should move. The
     estimates `μ̂, m̂` don't have to be exact; the spring corrects what's left.
   - **Damping comes from the inertia, not from tuning.** Choose `K_b` and a damping ratio
     `ξ` (1 = critically damped, ~0.7 = slightly faster with little overshoot). Then compute
     the damping that gives that ratio for the mass the spring actually moves:
     ```
     D_b = 𝒟{ M_b + M_h^b, K_b, ξ }                      (paper's Eq. 9)
     diagonal case:  D_b,i = 2 ξ sqrt( K_b,i · M_i )      (e.g. K = 40 N/m, M = 8 kg, ξ = 1 → D ≈ 36 N·s/m)
     ```
     `M_b = diag(m_b, m_b, I_z)` is the box inertia (`I_z = ⅔ m_b a² ≈ 3 kg·m²` for the
     current cube). `M_h^b` is the inertia of the arms (and robot) pressed against the box,
     seen from the box: while the hands are in contact, the box can't accelerate without
     also accelerating them. It can be computed from the operational-space inertia at
     each hand, `Λ_h = (J_h M⁻¹ J_hᵀ)⁻¹`, mapped through the grasp matrix. The paper's
     experiments found this hand–object inertia is not negligible. **First version:** use
     `M_b` alone, then add `M_h^b` if the box pushes overshoot or ring.
     `𝒟{M, K, ξ}` is the general (matrix) version: it finds the directions where `M` and
     `K` decouple (a generalized eigenproblem) and gives each of them the damping ratio `ξ`.
     Because the gains come from `K` and `ξ`, changing the stiffness doesn't require
     re-tuning the damping.
3. **Split between the hands (grasp matrix).** The grasp matrix `G` maps hand forces to the
   box wrench: `w = G f`, with the turning part coming from each contact's lever arm
   `r_h = c_h − p_box`. Choose how hard each hand pushes so that `G f` matches `w_des`, while
   each hand keeps a small minimum force so it stays on the box. With both hands on one face
   only the push direction and the turning moment can be produced (the sideways part of
   `w_des` is dropped). With `m_h = [r_h × d_h]_z`, the turning effect per newton of hand `h`:
   ```
   f_r + f_l = F
   m_r f_r + m_l f_l = M_z
   f_min ≤ f_h ≤ f_max        (solve as a tiny QP when a limit is hit)
   ```
   For symmetric hands `s` apart: `f_r = F/2 + M_z/s`, `f_l = F/2 − M_z/s`.
4. **Robot follows the box.** Keep the torso a fixed distance behind the hands, facing the box.
   The walking command is the speed of the hands plus a correction, turned into the robot's frame:
   ```
   p_torso,des = c_mid + standoff · n_face
   cmd_lin_vel = R_torsoᵀ [ v_contact + K_p (p_torso,des − p_torso) ]
   cmd_yaw_rate = ω_box + K_ψ,base (ψ_face − ψ_torso)
   ```
5. **Hands apply the forces (replace the depth PI loop).** The current depth admittance
   (a PI loop on the measured contact force) tracks noisily. Plan: replace it with hand
   impedance, as in the paper. Each hand becomes a soft spring `K_c` aimed a fixed depth
   behind the face, and the planned force is applied as feed-forward. Nothing is fed back
   from the force sensor:
   ```
   depth_h = f_h / K_c                   (no PI, no measured force in the loop)
   WBC hand task: lower stiffness K_c;  f_h already enters the WBC dynamics as a known force
   ```
   The measured force is then only used to detect contact. A spring also behaves well when
   contact is lost or not made yet, which a force loop doesn't.
6. **Send the results on.** The hand forces go to the hand controllers, the WBC and the MPC.
   The walking commands go to the MPC and the heading planners.

Test in this order: straight push → goal off to the side (steering) → change of final heading.

Not started in code yet: `push.py` only has the open-loop `PushForceController`.

Things to keep in mind:
- The hands must be able to reach: shoulders are at about 1.8 m high and the arm is 0.84 m
  long, so push at about 1.35 m.
- The box slides before it tips if `μ h < half width` (`h` = push height).
- A big final heading change can't be done from one face. That needs moving the hands to
  another face (the high-level planner's job, below).

### Later: high-level planner
Follow *Where to Touch, How to Contact* (Xie et al.): a learned policy picks **where to
touch** the box and **where the box should go next**; the box pose controller above carries
it out. `intention.py` already has the interface (`ContactIntention`) and a simple
hand-written placeholder (`HeuristicIntentionPlanner`). The paper's success test:
position error < 5 cm and rotation distance `1 − ⟨q_box, q_goal⟩² < 0.03`.

## Known issues
Found while writing the technical notes (`docs/technical_notes.tex`):
- **Missing `J̇_G q̇` in the CoM height task.** The task uses `data.acom[0][2]` as `J̇_G,z q̇`, but
  neither `computeAllTerms` nor `centerOfMass(q)` fills `acom`, so it stays zero. A random-state test
  gave `J̇_G q̇ = (2.05, −3.25, 0.42) m/s²` against `0` from the code.
  Fix: call `pin.centerOfMass(model, data, q, dq, 0*dq)` before reading `acom`.
- **Pre- vs post-impact reference.** The position entries of `x_ref` are end-of-stance (pre-impact)
  values, but they are compared with post-impact predictions. Check by logging `x⁺` against `x_ref`,
  or by flipping the signs of the `x_c, y_c` references. Note that the steady-state foot placement then
  changes. Walking probably works anyway because the momentum errors dominate the cost.
- **Stale comment.** `solve_mpc` says `Q` penalizes only `(L_x, L_y)`, but `Q` also weights `(x_c, y_c)` with 2.1.
- **Steering authority.** With hand spacing `s = 0.5 m` the hands cannot rotate the box in place within
  `f_max = 60 N`.
- **Large lean.** `Δx_c = h_p F / (m g) = 0.26 m`, because the box mass is a large fraction of the
  robot mass (8 kg vs 14 kg).

## Issues solved
- ✅ ~~WBC lagged behind the stepping trajectory~~ → separate gains for each WBC task
- ✅ ~~Footsteps went out of control~~ → the MPC applied the step before the in-step motion; fixed the order (move first, then step)
- ✅ ~~First step unstable~~ → added a foot friction limit to the WBC
- ✅ ~~Position drifted at zero speed~~ → track the swing foot's target velocity; detect touchdown by foot height
- ✅ ~~Walking speed limited to ~0.1–0.3 m/s~~ → lowered the CoM height (now up to 0.5 m/s)
- ✅ ~~Poor foot placement while turning~~ → replan mid-step
- ✅ ~~Robot walked in world directions instead of its own~~ → MuJoCo stores the base's linear
  velocity in the world frame, Pinocchio expects the base frame; it is now rotated: `v_base = R_baseᵀ v_world`
- ✅ ~~Stance foot swiveled, making the robot unstable~~ → no WBC task held the stance foot's orientation,
  because the point contact constrains only its linear acceleration. Added a stance-orientation task that
  mirrors the swing one: at touchdown the foot's yaw is latched (`R_des = Rz(ψ_touchdown)`, level) and a PD
  on the angular rows of the stance Jacobian drives the foot's angular velocity to zero (`w_stance_rot = 100`).
  The contact model still has no yaw moment, so add a contact `m_z` with `|m_z| ≤ μ_t f_z` if the foot slips again.

## TODO
- Box pose controller (above): object-level impedance → grasp-matrix force split → hand impedance
  (replacing the depth PI loop)
- Detect touchdown from joint torques instead of foot height (works on uneven ground)

## Residual RL (future)
Combine this model-based controller with learning: besides adding corrections to the
actions, let the policy tune model settings such as CoM height `z_H`, step time `T_s`,
step limits and WBC gains/weights.

## Notes
- The Pinocchio model is built from the MuJoCo file (`pin.buildModelsFromMJCF`).
- MuJoCo and Pinocchio order quaternions differently (`[w,x,y,z]` vs `[x,y,z,w]`) and store
  the base velocity in different frames; both are converted in `env.py`.
