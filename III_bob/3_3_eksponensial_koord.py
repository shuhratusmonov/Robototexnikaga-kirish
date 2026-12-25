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

def chizma():
    """R1 dan R2 ga bitta o'q atrofida silliq o'tish."""
    import matplotlib.pyplot as plt
    def uchlik(ax, R, p, L, nom=""):              # koordinata tizimi: x to'q sariq, y yashil, z ko'k
        for k, c in enumerate(("#D4481A", "tab:green", "tab:blue")):
            ax.quiver(*p, *(L*np.asarray(R)[:, k]), color=c, lw=2)
        ax.text(*p, "  " + nom)
    fig = plt.figure(figsize=(12, 5)); ax = fig.add_subplot(1, 2, 1, projection="3d")
    for k, s in enumerate(np.linspace(0, 1, 5)): uchlik(ax, R1 @ rodrigues(wb, s*th), (0.5*k, 0, 0), 0.3, f"{100*s:.0f} %")
    ax.set_xlim(-0.2, 2.4); ax.set_ylim(-0.4, 0.4); ax.set_zlim(-0.4, 0.2); ax.set_box_aspect((2.6, 0.8, 0.6), zoom=1.15); ax.view_init(20, -75); ax.set_title(f"asbob tizimining besh holati, jami {np.degrees(th):.0f} grad"); ax.set_yticks([]); ax.set_zticks([]); ax.set_xticks([])
    ax2 = fig.add_subplot(1, 2, 2); s = np.linspace(0, 1, 101)
    ax2.plot(s, [np.linalg.det(R1 @ rodrigues(wb, q*th)) for q in s], color="tab:green", lw=2, label="o'q va burchak bo'yicha")
    for burchak, c in ((th, "tab:blue"), (D(120), "tab:orange"), (np.pi, "tab:red")):   # sonlarni oddiy o'rtachalash
        ax2.plot(s, [np.linalg.det((1 - q)*np.eye(3) + q*rodrigues(wb, burchak)) for q in s], "--", color=c, label=f"sonlarni o'rtachalash, {np.degrees(burchak):.0f} grad")
    ax2.set_xlabel("yo'lning ulushi s"); ax2.set_ylabel("det R (1 bo'lishi shart)"); ax2.set_title("nega matritsa sonlarini o'rtachalab bo'lmaydi"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
