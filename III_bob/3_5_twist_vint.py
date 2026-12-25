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

def chizma():
    """Pozitsioner bilan burilish va vint bo'ylab tushish."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 5)); ax = fig.add_subplot(1, 2, 1)
    a = np.linspace(0, np.pi/2, 60); yol = np.array([exp_twist(S, t) @ [1.5, 0, 0.5, 1] for t in a])
    ax.plot(yol[:, 0], yol[:, 1], color="tab:blue", lw=2, label="nuqtaning yo'li, 90 grad"); ax.plot(1.2, 0, "k+", ms=14, label="aylanish o'qi")
    ax.plot(*yol[0, :2], "o", color="tab:green", label="boshlanish"); ax.plot(*yol[-1, :2], "o", color="tab:red", label="oxiri")
    ax.annotate("", yol[0, :2] + r_dot[:2], yol[0, :2], arrowprops=dict(arrowstyle="->", color="tab:purple", lw=2)); ax.text(1.51, 0.05, f"{np.linalg.norm(r_dot):.2f} m/s", color="tab:purple")
    ax.set_xlim(1.1, 1.65); ax.set_ylim(-0.08, 0.38); ax.set_aspect("equal"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_title("pozitsioner, h = 0"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d"); a = np.linspace(0, 8*2*np.pi, 600)
    v = np.array([exp_twist(S2, t) @ [0.603, 0.2, 0, 1] for t in a])*1000       # o'qdan 3 mm dagi nuqta
    ax2.plot(v[:, 0] - 600, v[:, 1] - 200, v[:, 2], color="tab:orange", lw=2); ax2.plot([0, 0], [0, 0], [0, -8], "k--", lw=1)
    ax2.set_xlabel("x - 600, mm"); ax2.set_ylabel("y - 200, mm"); ax2.set_zlabel("z, mm"); ax2.set_title("vint: 8 aylanishda 8 mm pastga")
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
