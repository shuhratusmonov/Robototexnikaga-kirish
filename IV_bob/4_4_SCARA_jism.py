"""4.4. SCARA (RRPR): ishchi organ tizimidagi vint o'qlari va asbob almashtirish."""
import numpy as np
from kin import fk_space, fk_body, screw_rev, screw_pri, Ad, Tinv

a1, a2, h0, lt = 0.325, 0.275, 0.40, 0.10
M = np.array([[1, 0, 0, a1 + a2], [0, -1, 0, 0], [0, 0, -1, h0 - lt], [0, 0, 0, 1.0]])
S = [screw_rev([0, 0, 1], [0, 0, 0]), screw_rev([0, 0, 1], [a1, 0, 0]),
     screw_pri([0, 0, -1]), screw_rev([0, 0, -1], [a1 + a2, 0, 0])]
B = [Ad(Tinv(M)) @ s for s in S]                                  # (4.15)
print(np.round(np.array(B), 3))                                   # 4.4-jadval
th = [np.radians(30), np.radians(60), 0.08, np.radians(45)]
Tb, Ts = fk_body(M, B, th), fk_space(M, S, th)
print(np.round(Tb, 4))
assert np.allclose(Tb, Ts)
assert np.allclose(Tb[:3, 3], [0.2815, 0.4375, 0.22], atol=1e-4)
assert np.isclose(np.degrees(np.arctan2(Tb[1, 0], Tb[0, 0])), 45)
# Asbob almashtirish: yangi asbob 60 mm uzun -> M o'zgaradi, umumiy holda B ham
# (bu yerda uzayish asbobning z o'qi bo'ylab, shuning uchun B sonlari o'zgarmaydi)
Tt = np.eye(4); Tt[2, 3] = 0.06
M2 = M @ Tt; B2 = [Ad(Tinv(Tt)) @ b for b in B]
assert np.allclose(B2, B)
assert np.allclose(fk_body(M2, B2, th), Tb @ Tt)
assert np.allclose(fk_body(M2, B2, th)[:3, 3], [0.2815, 0.4375, 0.16], atol=1e-4)
print("barcha sinovlar o'tdi")

def chizma():
    """SCARA robotining yuqoridan ko'rinishi va vertikal o'qi."""
    import matplotlib.pyplot as plt
    c1, c2 = th[0], th[0] + th[1]
    E = a1*np.array([np.cos(c1), np.sin(c1)]); U = E + a2*np.array([np.cos(c2), np.sin(c2)])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.8))
    ax1.plot([0, E[0]], [0, E[1]], lw=7, color="tab:blue", label="1-zveno"); ax1.plot([E[0], U[0]], [E[1], U[1]], lw=7, color="tab:orange", label="2-zveno")
    ax1.plot([0, E[0], U[0]], [0, E[1], U[1]], "ko")
    for k, c in ((0, "#D4481A"), (1, "tab:green")):
        ax1.annotate("", U + 0.1*Tb[:2, k], U, arrowprops=dict(arrowstyle="->", color=c, lw=2))
    ax1.set_xlim(-0.1, 0.55); ax1.set_ylim(-0.1, 0.6); ax1.set_aspect("equal"); ax1.legend(loc="upper left"); ax1.set_title("yuqoridan ko'rinish"); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m")
    r = np.hypot(*U)
    ax2.plot([0, 0, r], [0, h0, h0], "k", lw=5); ax2.plot([r, r], [h0, Tb[2, 3]], lw=5, color="tab:blue", label="tanlangan asbob")
    ax2.plot([r, r], [Tb[2, 3], Tb[2, 3] - 0.06], lw=5, color="tab:red", label="60 mm uzunroq asbob")
    ax2.set_xlim(-0.1, 0.8); ax2.set_ylim(0, 0.6); ax2.legend(); ax2.set_title("asbob uchining balandligi"); ax2.set_xlabel("bazadan masofa, m"); ax2.set_ylabel("z, m")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
