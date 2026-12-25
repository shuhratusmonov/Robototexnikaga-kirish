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

def chizma():
    """Asbob og'ganda datchik ko'rsatishi (yuk o'zgarmaydi)."""
    import matplotlib.pyplot as plt
    al = np.linspace(0, 90, 91); c, s = np.cos(np.radians(al)), np.sin(np.radians(al))
    F = np.array([sensor_wrench(np.array([[ci, 0, si], [0, 1, 0], [-si, 0, ci]]) @ R_down) for ci, si in zip(c, s)])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(al, F[:, 5], label="fz"); ax1.plot(al, F[:, 3], "--", label="fx"); ax1.plot(al, np.linalg.norm(F[:, 3:], axis=1), ":", color="gray", label="|f| = mg")
    ax1.set_ylabel("kuch, N"); ax1.set_title("kuch o'qdan o'qqa ko'chadi")
    ax2.plot(al, F[:, 1], color="tab:purple", label="my"); ax2.axhline(0, color="black", lw=0.8); ax2.set_ylabel("moment, N*m"); ax2.set_title("moment og'irlik markazining yelkasidan")
    for ax in (ax1, ax2): ax.set_xlabel("asbob qiyaligi, grad (0 - pastga, 90 - gorizontal)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
