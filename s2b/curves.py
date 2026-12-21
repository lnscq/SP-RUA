"""Clamped Euclidean and cumulative cubic SO(3) interpolation (paper Eq. 4)."""

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline
from scipy.spatial.transform import Rotation as Rot

from .model import DT


def rot(q):
    return Rot.from_quat(np.asarray(q), scalar_first=True)


def quat(r):
    return r.as_quat(scalar_first=True)


def degrees(xyz):
    return Rot.from_euler("xyz", xyz, degrees=True)


def left_jacobian(w):
    """SO(3) left Jacobian, with a series near the origin."""
    w = np.asarray(w)
    th2 = (w * w).sum(axis=-1)
    th = np.sqrt(th2)
    # Use stable coefficients at small angles.
    a = 0.5 * np.sinc(th / (2 * np.pi)) ** 2
    b = np.where(
        th2 < 1e-6, 1 / 6 - th2 / 120 + th2**2 / 5040, (th - np.sin(th)) / np.maximum(th**3, 1e-20)
    )
    cross = np.zeros(w.shape + (3,))
    cross[..., 0, 1], cross[..., 0, 2], cross[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    cross -= cross.swapaxes(-1, -2).copy()
    return np.eye(3) + a[..., None, None] * cross + b[..., None, None] * (cross @ cross)


class RotationSpline:
    """Interpolate wxyz keys while imposing zero endpoint angular rates.

    The first and last increments vanish.  For each interior increment x_j,
    the left-trivialized Jacobian block is R_prefix J_l(b_j x_j) b_j.
    """

    def __init__(self, knots, quats, tol=2e-13):
        self.knots = np.asarray(knots)
        n = len(self.knots)
        q = rot(quats)
        self.initial = q[0]
        t = np.r_[np.repeat(knots[0], 3), knots, np.repeat(knots[-1], 3)]
        self.basis = BSpline(t, np.eye(n + 2), 3, extrapolate=False)
        b = self._cum(self.knots[1:])
        delta = (q[:-1].inv() * q[1:]).as_rotvec()
        self.x = np.linalg.solve(np.diff(b, axis=0, prepend=np.zeros((1, n - 1))), delta)
        for i in range(12):
            pred, jac = self._eval(b, jacobian=True)
            err = (q[1:] * pred.inv()).as_rotvec()
            self.iterations = i
            self.residual = float(np.linalg.norm(err, axis=1).max())
            if self.residual < tol:
                break
            self.x += np.linalg.solve(jac, err.flatten()).reshape(-1, 3)
        else:
            raise ValueError(f"rotation interpolation did not converge ({self.residual:.3g} rad)")

    def _cum(self, t, d=0):
        b = self.basis(t, nu=d)
        return np.cumsum(b[:, ::-1], axis=1)[:, ::-1][:, 2:-1]

    def _eval(self, b, jacobian=False, db=None):
        r = Rot.from_quat(np.repeat(self.initial.as_quat()[None], len(b), axis=0))
        blocks = []
        omega = np.zeros((len(b), 3))
        for j, x in enumerate(self.x):
            weight = b[:, j, None]
            if jacobian:
                blocks.append((r.as_matrix() @ left_jacobian(weight * x)) * weight[:, :, None])
            if db is not None:
                omega += r.apply(x) * db[:, j, None]
            r = r * Rot.from_rotvec(weight * x)
        if jacobian:
            return r, np.concatenate(blocks, axis=2).reshape(len(b) * 3, -1)
        return r, omega

    def __call__(self, t):
        """Return quaternion and world angular velocity, inputs in seconds."""
        b = self._cum(np.atleast_1d(t))
        r, om = self._eval(b, db=self._cum(np.atleast_1d(t), 1))
        return quat(r), om


def smooth(u, d=0):
    """C² piecewise cubic with zero velocity and acceleration at both ends."""
    u = np.clip(np.asarray(u), 0, 1)
    return (4.5, 13.5, 27)[d] * (
        u ** (3 - d) - 3 * np.maximum(u - 1 / 3, 0) ** (3 - d) + 3 * np.maximum(u - 2 / 3, 0) ** (3 - d)
    )


def eased(knots, values, quaternions=False):
    """Insert collinear knots so an exact dwell has no pre-echo or overshoot."""
    u = np.array([0.0, 1 / 3, 2 / 3])
    t = np.r_[(knots[:-1, None] + np.diff(knots)[:, None] * u).ravel(), knots[-1]]
    w = smooth(u)
    if quaternions:
        q = rot(values)
        delta = (q[:-1].inv() * q[1:]).as_rotvec()
        mid = q[:-1].as_matrix()[:, None] @ Rot.from_rotvec(
            (delta[:, None] * w[:, None]).reshape(-1, 3)
        ).as_matrix().reshape(-1, 3, 3, 3)
        v = quat(Rot.from_matrix(mid.reshape(-1, 3, 3)))
    else:
        v = values[:-1, None] + np.diff(values, axis=0)[:, None] * w.reshape(
            (1, 3) + (1,) * (values.ndim - 1)
        )
        v = v.reshape((-1,) + values.shape[1:])
    return t, np.concatenate((v, values[-1:]))


LIMITS = np.array([0.65, np.inf, 1.15, 1.15, 0.85, 0.85])


def fit_poses(times, poses, stop=True):
    """Interpolate simultaneous poses, uniformly dilating the clock if needed.

    For stopped phases the exact peak linear speed is 2.25 * distance / dt.
    Smooth through-waypoint paths use the convex-hull bound of derivative
    control points. The control clock remains exactly 50 Hz in both cases.
    """
    times, poses = np.array(times, float), np.asarray(poses, float)
    if (
        times[0] != 0
        or np.any(np.diff(times) <= 0)
        or poses.shape != (len(times), 6, 7)
        or not np.isfinite(poses).all()
    ):
        raise ValueError("expected increasing times from zero and finite (N,6,7) poses")
    p = poses[:, :, :3]
    pos_t, pos = eased(times, p) if stop else (times, p)
    spline = make_interp_spline(pos_t, pos, k=3, bc_type="clamped")
    if stop:
        velocity = 2.25 * np.diff(p, axis=0) / np.diff(times)[:, None, None]
    else:
        velocity = spline.derivative().c
    peak = np.linalg.norm(velocity, axis=2).max(axis=0)
    n = int(np.ceil(times[-1] * max(1.0, (peak / LIMITS).max()) / DT - 1e-10))
    scale = n * DT / times[-1]
    t = np.linspace(0, times[-1], n + 1)
    ref = np.empty((n + 1, 6, 7))
    ref[:, :, :3] = spline(t)
    ang_peak = []
    errors = []
    for j in range(6):
        q = poses[:, j, 3:]
        kt, kq = eased(times, q, True) if stop else (times, q)
        if np.allclose(q, q[0], rtol=0.0, atol=1e-14):
            ref[:, j, 3:] = q[0] / np.linalg.norm(q[0])
            ang_peak.append(0.0)
            continue
        curve = RotationSpline(kt, kq)
        ref[:, j, 3:], omega = curve(t)
        errors.append(curve.residual)
        ang_peak.append(float(np.linalg.norm(omega, axis=-1).max() / scale))
    return (
        ref,
        t,
        dict(
            clock_scale=scale,
            speed_bounds_m_s=(peak / scale).tolist(),
            rotation_error_rad=max(errors, default=0.0),
            angular_speed_rad_s=ang_peak,
        ),
    )
