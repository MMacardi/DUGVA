"""Quaternion math for interpolating recorded camera-platform orientations."""

from __future__ import annotations

import math

import numpy as np



def unit_quaternion(q):
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.all(np.isfinite(q)) or np.linalg.norm(q) < 1e-9:
        raise ValueError("Invalid quaternion")
    return q / np.linalg.norm(q)


def euler_quaternion(roll, pitch, yaw):
    """ZYX body-to-world rotation; angles in degrees, quaternion wxyz."""
    r, p, y = [math.radians(v)/2 for v in (roll, pitch, yaw)]
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return unit_quaternion((cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy,
                            cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy))


def slerp(a, b, fraction):
    a, b = unit_quaternion(a), unit_quaternion(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    dot = min(1.0, dot)
    if dot > 0.9995:
        return unit_quaternion(a + fraction * (b - a))
    angle = math.acos(dot)
    return (math.sin((1 - fraction) * angle) * a + math.sin(fraction * angle) * b) / math.sin(angle)


def quaternion_matrix(q):
    w, x, y, z = unit_quaternion(q)
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def quaternion_euler(q):
    r = quaternion_matrix(q)
    return tuple(map(math.degrees, (
        math.atan2(r[2, 1], r[2, 2]),
        math.asin(float(np.clip(-r[2, 0], -1, 1))),
        math.atan2(r[1, 0], r[0, 0]),
    )))
