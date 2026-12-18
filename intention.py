'''
Box contact geometry: where the two hands touch the box to push it along a direction.

Orientations are 3x3 rotation matrices (object -> world). Use quat_wxyz_to_R for MuJoCo
quaternions, e.g. from env.get_box_state().
'''
import numpy as np

HANDS = ("right_hand", "left_hand")  # hand contact order (Pinocchio frame names)


def quat_wxyz_to_R(q):
    '''MuJoCo (w, x, y, z) quaternion -> rotation matrix.'''
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - w*z),     2*(x*z + w*y)],
        [2*(x*y + w*z),     1 - 2*(x*x + z*z), 2*(y*z - w*x)],
        [2*(x*z - w*y),     2*(y*z + w*x),     1 - 2*(x*x + y*y)],
    ])


class BoxGeometry:
    '''
    Box object geometry in its own frame (origin at the box center).
    Whether a face is pushable depends on the current orientation (a face pointing
    up or down is not), see pushable_faces().
    '''
    def __init__(self, half_extents, face_margin=0.1):
        self.half = np.asarray(half_extents, dtype=float)
        self.face_margin = face_margin  # keep contacts this far from face edges (m)

    @classmethod
    def from_mujoco(cls, mj_model, geom_name="box_geom", **kw):
        import mujoco
        gid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        return cls(mj_model.geom_size[gid].copy(), **kw)

    @staticmethod
    def pushable_faces(obj_R, max_tilt=np.radians(45)):
        '''Object-frame face axes whose world normal is within max_tilt of horizontal.'''
        up_obj = obj_R.T @ np.array([0.0, 0.0, 1.0])
        return [a for a in range(3) if abs(up_obj[a]) < np.sin(max_tilt)]

    def push_point(self, d_world, obj_pos, obj_R, push_height):
        '''
        Contact point whose push line (horizontal, along d_world, at push_height above the
        ground) passes through the box center in plan view, so the push translates without
        yawing the box. Returns (point, outward normal) in the object frame.
        '''
        d = np.array([d_world[0], d_world[1], 0.0])
        d /= np.linalg.norm(d)
        d_obj = obj_R.T @ d
        faces = self.pushable_faces(obj_R)
        axis = max(faces, key=lambda a: abs(d_obj[a]))      # face the push ray exits through
        # ray p(t) = p0 - d_obj * t, starting above/below the center at the push height,
        # intersected with the face plane p[axis] = -s * half[axis]
        s = np.sign(d_obj[axis])
        p0 = obj_R.T @ np.array([0.0, 0.0, push_height - obj_pos[2]])
        t = (p0[axis] + s * self.half[axis]) / d_obj[axis]
        p = p0 - d_obj * t
        p[axis] = -s * self.half[axis]                       # exactly on the face plane (rounding)
        for a in range(3):                                   # stay on the face, off the edges
            if a != axis:
                lim = max(self.half[a] - self.face_margin, 0.0)
                p[a] = np.clip(p[a], -lim, lim)
        n = np.zeros(3); n[axis] = -np.sign(d_obj[axis])
        return p, n

    def hand_push_points(self, d_world, obj_pos, obj_R, push_height, hand_spacing):
        '''
        Two contacts on the same face, hand_spacing apart horizontally and symmetric about
        push_point() so the net push still goes through the center. Returns
        (points (2, 3), normals (2, 3), centered) in the object frame, HANDS order.
        Right hand = robot's right while facing into the face (pushing along -normal).
        If the pair would run off the face, both are shifted together and centered=False
        (the push then also yaws the box).
        '''
        p, n = self.push_point(d_world, obj_pos, obj_R, push_height)
        n_w = obj_R @ n
        fwd = -n_w[:2] / np.linalg.norm(n_w[:2])             # robot faces into the face
        right_w = np.array([fwd[1], -fwd[0], 0.0])             # fwd rotated -90 deg about z
        o = obj_R.T @ right_w * (0.5 * hand_spacing)           # half-offset, object frame (in face plane)

        axis = int(np.argmax(np.abs(n)))
        p_c = p.copy()
        for a in range(3):
            if a != axis:
                lim = max(self.half[a] - self.face_margin, 0.0) - abs(o[a])
                if lim < 0:
                    raise ValueError(f"hand_spacing {hand_spacing} m does not fit on the face")
                p_c[a] = np.clip(p_c[a], -lim, lim)
        centered = np.allclose(p_c, p)
        pts = np.stack([p_c + o, p_c - o])                     # [right, left]
        return pts, np.stack([n, n]), centered
