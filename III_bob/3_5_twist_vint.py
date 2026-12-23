"""Robototexnikaga kirish darsligi, 3.5-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np
from scipy.linalg import expm

def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

def se3(S):                                       # (3.20)
    M = np.zeros((4, 4)); M[:3, :3] = skew(S[:3]); M[:3, 3] = S[3:]
    return M

def screw_axis(s_hat, q, h):                      # (3.22)
    s_hat = np.asarray(s_hat, float)
    return np.r_[s_hat, -np.cross(s_hat, q) + h*s_hat]

def exp_twist(S, th):                             # (3.23)
    w, v = S[:3], S[3:]
    T = np.eye(4)
    if np.linalg.norm(w) < 1e-12:
        T[:3, 3] = v*th
        return T
    W = skew(w)
    T[:3, :3] = np.eye(3) + np.sin(th)*W + (1 - np.cos(th))*W @ W
    G = np.eye(3)*th + (1 - np.cos(th))*W + (th - np.sin(th))*W @ W
    T[:3, 3] = G @ v
    return T

def Ad(T):                                        # (3.21)
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6)); A[:3, :3] = R; A[3:, 3:] = R; A[3:, :3] = skew(p) @ R
    return A

# a) Pozitsioner
S = screw_axis([0, 0, 1], [1.2, 0, 0.5], 0)
T = exp_twist(S, np.pi/2)
r = T @ np.array([1.5, 0, 0.5, 1])
Vs = S*0.3
r_dot = np.cross(Vs[:3], [1.5, 0, 0.5]) + Vs[3:]
print("S =", S, "\n", T.round(4), "\nnuqta:", r[:3].round(4), " tezlik:", r_dot.round(4))
assert np.allclose(T, expm(se3(S)*np.pi/2))
assert np.allclose(r[:3], [1.2, 0.3, 0.5]) and np.allclose(r_dot, [0, 0.09, 0])

# b) Vint burash
h = 0.001/(2*np.pi)
S2 = screw_axis([0, 0, -1], [0.6, 0.2, 0], h)
T8 = exp_twist(S2, 8*2*np.pi)
print("8 aylanishdan keyin:", T8[:3, 3].round(5), " o'q tezligi:", round(h*300*2*np.pi/60*1000, 2), "mm/s")
assert np.allclose(T8[:3, :3], np.eye(3)) and np.allclose(T8[:3, 3], [0, 0, -0.008])

# Vintburagich tizimi: z_t pastga, boshi vint o'qida
T_st = np.eye(4); T_st[:3, :3] = np.diag([1, -1, -1]); T_st[:3, 3] = [0.6, 0.2, 0.05]
th_dot = 31.4
Vb = np.array([0, 0, th_dot, 0, 0, h*th_dot])     # jismning tezlik vinti
assert np.allclose(Ad(T_st) @ Vb, S2*th_dot)       # (3.21): Vs = S * theta_dot
print("barcha sinovlar o'tdi")
