"""4.3. 6R kollaborativ robot (UR5 o'lchamlari): bazaviy tizimdagi vint o'qlari."""
import numpy as np
from kin import fk_space, screw_rev

W1, W2, L1, L2, H1, H2 = 0.109, 0.082, 0.425, 0.392, 0.089, 0.095   # m, [3] bo'yicha
M = np.array([[-1, 0, 0, L1 + L2], [0, 0, 1, W1 + W2], [0, 1, 0, H1 - H2], [0, 0, 0, 1.0]])
S = [screw_rev([0, 0, 1], [0, 0, 0]),
     screw_rev([0, 1, 0], [0, 0, H1]),
     screw_rev([0, 1, 0], [L1, 0, H1]),
     screw_rev([0, 1, 0], [L1 + L2, 0, H1]),
     screw_rev([0, 0, -1], [L1 + L2, W1, 0]),
     screw_rev([0, 1, 0], [L1 + L2, 0, H1 - H2])]
print(np.round(np.array(S), 3))                                   # 4.3-jadval
T1 = fk_space(M, S, [0, -np.pi/2, 0, 0, np.pi/2, 0])
print(np.round(T1, 3))
assert np.allclose(T1, [[0, -1, 0, 0.095], [1, 0, 0, 0.109], [0, 0, 1, 0.988], [0, 0, 0, 1]], atol=1e-9)
T2 = fk_space(M, S, np.radians([30, -60, 90, -120, -90, 0]))      # olish holati
print(np.round(T2, 4))
assert np.allclose(T2[:3, 2], [0, 0, -1]) and np.allclose(T2[:3, 3], [0.5058, 0.4179, 0.1791], atol=1e-4)
# Aylanish matritsasi har doim SO(3) da qoladi
rng = np.random.default_rng(2)
for _ in range(300):
    R = fk_space(M, S, rng.uniform(-np.pi, np.pi, 6))[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
try:
    import modern_robotics as mr
    assert np.allclose(mr.FKinSpace(M, np.array(S).T, np.radians([30, -60, 90, -120, -90, 0])), T2)
    print("Modern Robotics bilan mos")
except ImportError:
    pass
print("barcha sinovlar o'tdi")
