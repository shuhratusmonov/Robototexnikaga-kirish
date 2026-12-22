"""Robototexnikaga kirish darsligi, 3.6-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])

def Ad(T):
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6)); A[:3, :3] = R; A[3:, 3:] = R; A[3:, :3] = skew(p) @ R
    return A

def Tinv(T):
    R, p = T[:3, :3], T[:3, 3]
    M = np.eye(4); M[:3, :3] = R.T; M[:3, 3] = -R.T @ p
    return M

g, m, r_b = 9.81, 4.0, np.array([0.02, 0.0, 0.12])

def sensor_wrench(R_sb):                            # (3.28)
    f_b = R_sb.T @ np.array([0, 0, -m*g])
    return np.r_[np.cross(r_b, f_b), f_b]

R_down = np.diag([1.0, -1.0, -1.0])                  # Rot(x, 180)
R_hor = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
F_a, F_b = sensor_wrench(R_down), sensor_wrench(R_hor)
print("pastga:", F_a.round(3), "\ngorizontal:", F_b.round(3))

# (3.27): massa markazidagi {c} tizimdan datchik tizimiga
T_bc = np.eye(4); T_bc[:3, 3] = r_b
F_c = np.r_[0, 0, 0, R_down.T @ [0, 0, -m*g]]
assert np.allclose(Ad(Tinv(T_bc)).T @ F_c, F_a)

# Quvvat tizimga bog'liq emas (3.26)
T_sb = np.eye(4); T_sb[:3, :3] = R_down; T_sb[:3, 3] = [0.6, 0.1, 0.4]
V_b = np.array([0.1, -0.2, 0.3, 0.05, 0.0, -0.1])
V_s = Ad(T_sb) @ V_b
F_s = Ad(Tinv(T_sb)).T @ F_a                          # F_s = Ad_{T_bs}^T F_b
assert np.isclose(V_s @ F_s, V_b @ F_a)

# Yukni aniqlash: ikki o'lchashdan m va r
m_est = np.linalg.norm(F_a[3:]) / g
rx, ry = -F_a[1]/F_a[5], F_a[0]/F_a[5]
rz = F_b[1]/F_b[3]
print(f"m = {m_est:.2f} kg, r = ({rx:.3f}, {ry:.3f}, {rz:.3f}) m")
assert np.isclose(m_est, 4.0) and np.allclose([rx, ry, rz], r_b)
print("barcha sinovlar o'tdi")
