"""9.5-paragraf. Yo'l bo'ylab dinamika va fazaviy tekislik (9.22)-(9.27): tezlik chegarasi egri chizig'i."""
import numpy as np
from scipy.optimize import linprog
from traj import joint_line, path_coeffs, p2r

QA, QB = np.radians([-30, 60]), np.radians([60, -30])
TMAX, WMAX = np.array([180.0, 60.0]), 2 * np.pi * 6000 / 60 / 100      # N*m; rad/s (6000 ayl/min, G = 100)

def bounds(a, b, c, x, tmax=TMAX):
    """(9.25): berilgan x = s'^2 da s'' ning ruxsat etilgan oralig'i [L, U]."""
    lo, hi = -np.inf, np.inf
    for ai, bi, ci, ti in zip(a, b, c, tmax):
        r1, r2 = (-ti - bi * x - ci) / ai, (ti - bi * x - ci) / ai
        lo, hi = max(lo, min(r1, r2)), min(hi, max(r1, r2))
    return lo, hi

def mvc(a, b, c, tmax=TMAX):
    """(9.26): L(s, x) <= U(s, x) bajariladigan eng katta x (chiziqli dastur)."""
    G = np.vstack([np.c_[a, b], -np.c_[a, b]]); h = np.r_[tmax - c, tmax + c]
    r = linprog([0, -1], A_ub=G, b_ub=h, bounds=[(None, None), (0, 1e4)], method='highs')
    return r.x[1]

if __name__ == '__main__':
    p = p2r(3.0); path = joint_line(QA, QB)
    for sk in (0.0, 0.5, 1.0):
        a, b, c = path_coeffs(*path(sk), p)
        print(f's = {sk}: a = {a.round(3)}, b = {b.round(3)}, c = {c.round(2)}, MVC: s\'max = {np.sqrt(mvc(a, b, c)):.2f} 1/s')
    a, b, c = path_coeffs(*path(0.5), p); xm = mvc(a, b, c)
    lo, hi = bounds(a, b, c, xm); assert abs(hi - lo) < 1e-6 * max(1, abs(hi))      # MVC da L = U
    lo, hi = bounds(a, b, c, 0.0); print(f's = 0,5, s\' = 0: {lo:.2f} <= s\'\' <= {hi:.2f}')
    xv = (WMAX / np.abs(QB - QA).max())**2
    print(f'tezlik chegarasi: s\' <= {np.sqrt(xv):.2f} 1/s')
    assert np.isclose(np.sqrt(xv), 4.0, atol=1e-6) and np.sqrt(xm) > 4.0
    print("barcha sinovlar o'tdi")

def chizma():
    """Fazaviy tekislikdagi tezlik chegaralari."""
    import matplotlib.pyplot as plt
    sk = np.linspace(0, 1, 101); m = [np.sqrt(mvc(*path_coeffs(*path(i), p))) for i in sk]
    fig, ax = plt.subplots(figsize=(7, 4.5)); ch = np.minimum(m, np.sqrt(xv))
    ax.plot(sk, m, color="tab:blue", label="moment chegarasi (MVC)"); ax.axhline(np.sqrt(xv), color="tab:red", ls="--", label="dvigatel tezligi chegarasi")
    ax.fill_between(sk, 0, ch, color="tab:green", alpha=0.2, label="ruxsat etilgan soha")
    ax.set_ylim(0, 20); ax.set_xlabel("yo'l parametri s"); ax.set_ylabel("s', 1/s"); ax.legend(loc="upper left")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
