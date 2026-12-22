"""Robototexnikaga kirish darsligi, 3.3-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np
from scipy.linalg import expm

def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

def rodrigues(w_hat, th):                       # (3.13)
    W = skew(w_hat)
    return np.eye(3) + np.sin(th)*W + (1 - np.cos(th))*W @ W

def log_SO3(R):                                 # (3.14) va maxsus hollar
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3), 0.0                 # R = I: o'q aniqlanmagan
    if np.pi - th < 1e-6:                       # theta = pi
        M = R + np.eye(3)
        k = np.argmax(np.linalg.norm(M, axis=0))
        return M[:, k] / np.linalg.norm(M[:, k]), np.pi
    W = (R - R.T) / (2*np.sin(th))
    return np.array([W[2, 1], W[0, 2], W[1, 0]]), th

D = np.radians
Rx = lambda t: rodrigues([1, 0, 0], t)
Ry = lambda t: rodrigues([0, 1, 0], t)
Rz = lambda t: rodrigues([0, 0, 1], t)

# 1) (1,1,1) o'qi atrofida 120 gradus: o'qlar o'rin almashadi
w = np.ones(3) / np.sqrt(3)
R = rodrigues(w, D(120))
assert np.allclose(R, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
assert np.allclose(R, expm(skew(w)*D(120)))

# 2) Asbob yo'nalishini interpolyatsiya qilish
R1 = Rz(D(30)) @ Rx(D(180))
R2 = Rz(D(75)) @ Ry(D(20)) @ Rx(D(180))
wb, th = log_SO3(R1.T @ R2)
Rmid = R1 @ rodrigues(wb, th/2)
w_b = wb*th/0.8
w_s = R1 @ w_b                                  # (3.12)
print("theta =", round(np.degrees(th), 2), " o'q =", wb.round(3))
print("o'rtadagi z o'qi:", Rmid[:, 2].round(3), " |w| =", round(th/0.8, 3), "rad/s")
print("w_s =", w_s.round(3))
assert np.allclose(R1 @ rodrigues(wb, th), R2)
assert np.isclose(np.degrees(th), 49.03, atol=0.01)

# 3) Maxsus hol: theta = pi
a, t = log_SO3(Rx(np.pi))
assert np.isclose(t, np.pi) and np.allclose(np.abs(a), [1, 0, 0])
print("barcha sinovlar o'tdi")
