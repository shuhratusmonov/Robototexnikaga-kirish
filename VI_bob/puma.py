"""VI bob: PUMA turidagi 6R robot (sferik bilak) modeli va analitik teskari kinematikasi."""
import numpy as np
from kin import screw_rev, fk_space, exp6

H, D_OFF, A2, A3, D6 = 0.50, 0.15, 0.43, 0.43, 0.10
# nol holat: qo'l gorizontal, +x bo'ylab cho'zilgan; asbob o'qi z_b = +x_s
M = np.array([[0, 0, 1, A2 + A3 + D6], [0, -1, 0, D_OFF], [1, 0, 0, H], [0, 0, 0, 1.]])
_w = [[0, 0, 1], [0, -1, 0], [0, -1, 0], [1, 0, 0], [0, -1, 0], [1, 0, 0]]
_q = [[0, 0, 0], [0, 0, H], [A2, 0, H], [0, D_OFF, H], [A2 + A3, D_OFF, H], [0, D_OFF, H]]
S = [screw_rev(w, q) for w, q in zip(_w, _q)]

def Rx(a):
    c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def ik_puma(T, arm=(1, 1), wrist=1):
    """arm = (yelka: +1 old/-1 orqa, tirsak: +1/-1), wrist = +1/-1.  (6.8)-(6.15)"""
    R, p = T[:3, :3], T[:3, 3]
    pw = p - D6 * R[:, 2]                                         # (6.8)
    rho2 = pw[0]**2 + pw[1]**2 - D_OFF**2
    if rho2 < 0: return None
    r = arm[0] * np.sqrt(rho2)
    t1 = np.arctan2(pw[1], pw[0]) - np.arctan2(D_OFF, r)          # (6.9)
    s = pw[2] - H
    c3 = (r**2 + s**2 - A2**2 - A3**2) / (2 * A2 * A3)            # (6.10)
    if abs(c3) > 1: return None
    t3 = np.arctan2(arm[1] * np.sqrt(1 - c3**2), c3)
    t2 = np.arctan2(s, r) - np.arctan2(A3 * np.sin(t3), A2 + A3 * np.cos(t3))   # (6.11)
    R03 = (exp6(S[0], t1) @ exp6(S[1], t2) @ exp6(S[2], t3))[:3, :3]
    Rw = R03.T @ R @ M[:3, :3].T                                  # (6.12) = Rx(t4) Ry(-t5) Rx(t6)
    b = np.arctan2(wrist * np.hypot(Rw[0, 1], Rw[0, 2]), Rw[0, 0])  # (6.14)
    if abs(np.sin(b)) < 1e-9:                                     # bilak singulyarligi
        t4, t6 = 0.0, np.arctan2(-Rw[1, 2], Rw[1, 1])      # b = 0 va b = +-pi uchun ham
    else:
        t4 = np.arctan2(Rw[1, 0] / np.sin(b), -Rw[2, 0] / np.sin(b))
        t6 = np.arctan2(Rw[0, 1] / np.sin(b), Rw[0, 2] / np.sin(b))
    return np.array([t1, t2, t3, t4, -b, t6])

def all_solutions(T):
    out = []
    for a0 in (1, -1):
        for a1 in (1, -1):
            for w in (1, -1):
                th = ik_puma(T, (a0, a1), w)
                if th is not None: out.append((a0, a1, w, th))
    return out
