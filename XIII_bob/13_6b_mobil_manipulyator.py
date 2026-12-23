"""13.6-paragraf (davomi). Mobil manipulyator: mekanum asos + 2R qo'l, Yakobian (13.15) va
vaznli psevdoteskari (13.16) bilan asos va qo'l harakatini taqsimlash."""
import numpy as np
from mobile import mm_fk, mm_jacobian, mm_rates

q = np.array([0, 0, 0, np.radians(30), np.radians(60)])   # (phi, x, y, th1, th2)
print("ishchi organ:", np.round(mm_fk(q), 4))
J = mm_jacobian(q)                                         # (13.15)
print("J_e =\n", np.round(J, 4))
v = np.array([0.1, 0.0])                                   # kerakli ishchi organ tezligi, m/s
R = {}
for name, W in (("teng vaznlar", np.eye(5)), ("asos 10 marta og'ir", np.diag([10, 10, 10, 1, 1]))):
    qd = mm_rates(q, v, W); R[name] = qd                   # (13.16)
    print(f"{name:20s}: asos {np.round(qd[:3], 4)}, qo'l {np.round(qd[3:], 4)}, J qd = {np.round(J @ qd, 6)}")
assert np.allclose(mm_fk(q), [0.2 + 0.4 * np.cos(np.pi / 6), 0.5]) and np.allclose(J @ R["teng vaznlar"], v)
assert np.linalg.norm(R["asos 10 marta og'ir"][:3]) < np.linalg.norm(R["teng vaznlar"][:3])
print("barcha sinovlar o'tdi")

def chizma():
    """Mobil manipulyator holati va harakatning asos bilan qo'l orasida taqsimlanishi."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5)); y = np.array([0.2, 0]); t = y + 0.4 * np.array([np.cos(q[3]), np.sin(q[3])]); e = mm_fk(q)
    ax1.fill([-0.3, 0.3, 0.3, -0.3], [-0.2, -0.2, 0.2, 0.2], color="lightgray", label="asos"); ax1.plot(*np.array([y, t, e]).T, "o-", color="tab:blue", lw=5, mfc="white", label="2R qo'l")
    ax1.annotate("", e + [0.15, 0], e, arrowprops=dict(arrowstyle="->", color="tab:red", lw=2)); ax1.set_aspect("equal"); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m"); ax1.legend(loc="upper left")
    x = np.arange(5)
    for i, (nom, qd) in enumerate(R.items()): ax2.bar(x + 0.4 * i - 0.2, qd, 0.4, label=nom)
    ax2.axhline(0, color="black", lw=1); ax2.set_xticks(x); ax2.set_xticklabels(["phi", "x", "y", "theta1", "theta2"]); ax2.set_ylabel("tezlik, rad/s yoki m/s"); ax2.legend(); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
