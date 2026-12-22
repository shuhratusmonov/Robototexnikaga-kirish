"""VI bob: Stanford turidagi RRPRRR robot modeli va analitik teskari kinematikasi."""
import numpy as np
from kin import screw_rev, screw_pri, fk_space, exp6

H, D_OFF, L0, D6 = 0.45, 0.12, 0.30, 0.10
# nol holat: qo'l gorizontal +x bo'ylab, ilgarilanma bo'g'im theta3 = 0 da bilak markazi x = L0 da
M = np.array([[0, 0, 1, L0 + D6], [0, -1, 0, D_OFF], [1, 0, 0, H], [0, 0, 0, 1.]])
S = [screw_rev([0, 0, 1], [0, 0, 0]), screw_rev([0, -1, 0], [0, 0, H]), screw_pri([1, 0, 0]),
     screw_rev([1, 0, 0], [0, D_OFF, H]), screw_rev([0, -1, 0], [L0, D_OFF, H]), screw_rev([1, 0, 0], [0, D_OFF, H])]
STROKE = (0.0, 0.80)

def ik_stanford(T, arm=1, wrist=1):
    """(6.8), (6.9), (6.15), (6.16): arm = +1 old / -1 orqa yechim, wrist = +1/-1."""
    R, p = T[:3, :3], T[:3, 3]
    pw = p - D6 * R[:, 2]
    rho2 = pw[0]**2 + pw[1]**2 - D_OFF**2
    if rho2 < 0: return None
    r = arm * np.sqrt(rho2); s = pw[2] - H
    t1 = np.arctan2(pw[1], pw[0]) - np.arctan2(D_OFF, r)
    t2 = np.arctan2(s, r)                                         # (6.15)
    t3 = np.hypot(r, s) - L0                                      # (6.16)
    if not (STROKE[0] <= t3 <= STROKE[1]): return None
    R03 = (exp6(S[0], t1) @ exp6(S[1], t2))[:3, :3]
    Rw = R03.T @ R @ M[:3, :3].T
    b = np.arctan2(wrist * np.hypot(Rw[0, 1], Rw[0, 2]), Rw[0, 0])
    if abs(np.sin(b)) < 1e-9:
        t4, t6 = 0.0, np.arctan2(-Rw[1, 2], Rw[1, 1])      # b = 0 va b = +-pi uchun ham
    else:
        t4 = np.arctan2(Rw[1, 0] / np.sin(b), -Rw[2, 0] / np.sin(b))
        t6 = np.arctan2(Rw[0, 1] / np.sin(b), Rw[0, 2] / np.sin(b))
    return np.array([t1, t2, t3, t4, -b, t6])
