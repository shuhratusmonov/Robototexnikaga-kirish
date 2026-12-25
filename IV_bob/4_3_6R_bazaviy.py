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
print(np.round(np.array(S), 3))                                   # 4.2-jadval
# Tekshiruv holati: asos 90 grad, 1-zveno tik, 2-zveno gorizontal. Javob chizmadan ko'rinadi:
# x = -(W1 + W2), y = L2, z = H1 + L1 - H2
T1 = fk_space(M, S, np.radians([90, -90, 90, 0, 0, 0]))
print(np.round(T1, 3))
assert np.allclose(T1, [[0, 0, -1, -(W1 + W2)], [-1, 0, 0, L2], [0, 1, 0, H1 + L1 - H2], [0, 0, 0, 1]], atol=1e-9)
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

def nuqtalar(th):
    """Bo'g'im markazlarining o'rni: har nuqta o'z zvenosi bilan birga ko'chadi."""
    X = L1 + L2; Q = [(0, (0, 0, 0)), (1, (0, 0, H1)), (1, (0, W1, H1)), (2, (L1, W1, H1)), (3, (X, W1, H1)), (5, (X, W1, H1 - H2)), (6, (X, W1 + W2, H1 - H2))]
    return np.array([(fk_space(np.eye(4), S[:k], th[:k]) @ [*q, 1])[:3] for k, q in Q])

def chizma():
    """Robotning nol holati va olish holati."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 5.5)); rang = ["gray", "gray", "tab:blue", "tab:orange", "tab:green", "tab:green"]
    for j, (nom, th) in enumerate((("nol holat", np.zeros(6)), ("olish holati", np.radians([30, -60, 90, -120, -90, 0])))):
        ax = fig.add_subplot(1, 2, j + 1, projection="3d"); q = nuqtalar(th); T = fk_space(M, S, th); assert np.allclose(q[-1], T[:3, 3])
        for a, b, c in zip(q[:-1], q[1:], rang): ax.plot(*np.array([a, b]).T, color=c, lw=6)
        ax.plot(*q.T, "ko", ms=5); ax.plot(q[:, 0], q[:, 1], -0.1, color="lightgray", lw=2)       # poldagi soya
        for k, c in enumerate(("tab:red", "tab:green", "tab:blue")): ax.quiver(*T[:3, 3], *(0.15*T[:3, k]), color=c, lw=2)
        ax.set_xlim(-0.1, 0.9); ax.set_ylim(-0.3, 0.7); ax.set_zlim(-0.1, 0.9); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_zlabel("z, m")
        ax.set_title(f"{nom}: flanets ({T[0, 3]:.3f}; {T[1, 3]:.3f}; {T[2, 3]:.3f}) m")
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
