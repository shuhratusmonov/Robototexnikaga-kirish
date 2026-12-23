"""4.2. Eksponensiallar ko'paytmasi (PoE) formulasi: 3R manipulyator, 3R+P misoli."""
import numpy as np
from kin import exp6, fk_space, screw_rev, screw_pri

L1, L2, L3 = 0.40, 0.30, 0.10
M = np.eye(4); M[0, 3] = L1 + L2 + L3                         # nol holat (4.5)
S = [screw_rev([0, 0, 1], [0, 0, 0]),                        # (0,0,1, 0,0,0)
     screw_rev([0, 0, 1], [L1, 0, 0]),                       # (0,0,1, 0,-L1,0)
     screw_rev([0, 0, 1], [L1 + L2, 0, 0])]                  # (0,0,1, 0,-(L1+L2),0)
th = np.radians([30, 45, -45])
T = fk_space(M, S, th)
print(np.round(T, 4))
assert np.allclose(T[:2, 3], [0.5107, 0.5398], atol=1e-4)
# Zanjir usuli bilan taqqoslash (tasodifiy 500 ta konfiguratsiya)
def chain(th):
    T = np.eye(4); a = [0, L1, L2]
    for ai, ti in zip(a, th):
        Tr = np.eye(4); Tr[0, 3] = ai; T = T @ Tr @ exp6([0, 0, 1, 0, 0, 0], ti)
    Tr = np.eye(4); Tr[0, 3] = L3; return T @ Tr
rng = np.random.default_rng(0)
for _ in range(500):
    q = rng.uniform(-np.pi, np.pi, 3); assert np.allclose(fk_space(M, S, q), chain(q))
# Ilgarilanma bo'g'imli misol: 3R ning uchiga z bo'ylab vertikal o'q (RRRP)
M4 = M.copy(); S4 = S + [screw_pri([0, 0, -1])]
T4 = fk_space(M4, S4, list(th) + [0.05])
assert np.allclose(T4[:3, 3], T[:3, 3] + [0, 0, -0.05])
try:
    import modern_robotics as mr
    assert np.allclose(mr.FKinSpace(M, np.array(S).T, th), T); print("Modern Robotics bilan mos")
except ImportError:
    pass
print("barcha sinovlar o'tdi")
