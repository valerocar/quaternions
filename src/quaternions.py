from __future__ import annotations
import numpy as np

# Quaternion utilities using scalar-first convention: q = [w, x, y, z]
# All functions are pure and side-effect free.

def normalize_quaternion(q: np.ndarray) -> np.ndarray:
	q = np.asarray(q, dtype=float)
	norm = np.linalg.norm(q)
	if norm == 0:
		raise ValueError("Zero-norm quaternion")
	return q / norm


def quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
	w1, x1, y1, z1 = q1
	w2, x2, y2, z2 = q2
	return np.array([
		w1*w2 - x1*x2 - y1*y2 - z1*z2,
		w1*x2 + x1*w2 + y1*z2 - z1*y2,
		w1*y2 - x1*z2 + y1*w2 + z1*x2,
		w1*z2 + x1*y2 - y1*x2 + z1*w2,
	])


def axis_angle_to_quaternion(axis: np.ndarray, angle_rad: float) -> np.ndarray:
	axis = np.asarray(axis, dtype=float)
	norm = np.linalg.norm(axis)
	if norm == 0:
		raise ValueError("Axis must be non-zero")
	axis = axis / norm
	half = angle_rad / 2.0
	s = np.sin(half)
	return np.array([np.cos(half), axis[0]*s, axis[1]*s, axis[2]*s])


def quaternion_conjugate(q: np.ndarray) -> np.ndarray:
	w, x, y, z = q
	return np.array([w, -x, -y, -z])


def rotate_vectors(q: np.ndarray, vectors: np.ndarray) -> np.ndarray:
	"""Rotate 3D vectors by unit quaternion q.
	vectors: shape (N,3)
	"""
	q = normalize_quaternion(q)
	w, x, y, z = q
	# Rotation matrix from unit quaternion (scalar-first)
	r00 = 1 - 2*(y*y + z*z)
	r01 = 2*(x*y - z*w)
	r02 = 2*(x*z + y*w)
	r10 = 2*(x*y + z*w)
	r11 = 1 - 2*(x*x + z*z)
	r12 = 2*(y*z - x*w)
	r20 = 2*(x*z - y*w)
	r21 = 2*(y*z + x*w)
	r22 = 1 - 2*(x*x + y*y)
	R = np.array([[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]])
	return vectors @ R.T


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
	"""Spherical linear interpolation between unit quaternions.
	Clamps to handle near-alignment.
	"""
	q0 = normalize_quaternion(q0)
	q1 = normalize_quaternion(q1)
	dot = np.dot(q0, q1)
	if dot < 0.0:
		q1 = -q1
		dot = -dot
	DOT_EPS = 0.9995
	if dot > DOT_EPS:
		result = q0 + t*(q1 - q0)
		return normalize_quaternion(result)
	theta_0 = np.arccos(dot)
	theta = theta_0 * t
	q2 = (q1 - q0*dot)
	q2 = q2 / np.linalg.norm(q2)
	return q0*np.cos(theta) + q2*np.sin(theta)
