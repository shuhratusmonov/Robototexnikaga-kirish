"""IV bob uchun umumiy funksiyalar: so(3)/se(3), matritsali eksponenta, PoE."""
import numpy as np

def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

def exp6(S, th):
    """e^{[S]th}: S = (w, v) vint o'qi, th - bo'g'im koordinatasi (3.23)."""
    w, v = np.asarray(S[:3], float), np.asarray(S[3:], float)
    T = np.eye(4)
    if np.allclose(w, 0):                       # ilgarilanma bo'g'im
        T[:3, 3] = v * th
        return T
    W = skew(w)
    R = np.eye(3) + np.sin(th) * W + (1 - np.cos(th)) * W @ W
    G = np.eye(3) * th + (1 - np.cos(th)) * W + (th - np.sin(th)) * W @ W
    T[:3, :3], T[:3, 3] = R, G @ v
    return T

def Ad(T):
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6)); A[:3, :3] = R; A[3:, 3:] = R; A[3:, :3] = skew(p) @ R
    return A

def Tinv(T):
    R, p = T[:3, :3], T[:3, 3]
    Ti = np.eye(4); Ti[:3, :3] = R.T; Ti[:3, 3] = -R.T @ p
    return Ti

def fk_space(M, Slist, th):
    """(4.13): T = e^{[S1]th1} ... e^{[Sn]thn} M"""
    T = np.eye(4)
    for S, t in zip(Slist, th):
        T = T @ exp6(S, t)
    return T @ M

def fk_body(M, Blist, th):
    """(4.16): T = M e^{[B1]th1} ... e^{[Bn]thn}"""
    T = M.copy()
    for B, t in zip(Blist, th):
        T = T @ exp6(B, t)
    return T

def screw_rev(w, q):
    """Aylanma bo'g'im: S = (w, -w x q)  (4.14)"""
    w = np.asarray(w, float); return np.r_[w, -np.cross(w, q)]

def screw_pri(v):
    """Ilgarilanma bo'g'im: S = (0, v)  (4.15)"""
    return np.r_[0, 0, 0, np.asarray(v, float)]
