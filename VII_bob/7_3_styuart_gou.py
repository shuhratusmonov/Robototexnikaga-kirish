"""7.3-paragraf. Styuart-Goff platformasi: (7.10) teskari va (7.12)-(7.13) to'g'ri kinematika."""
import numpy as np
from parallel import AS, BS, H0, rpy, sg_ik, sg_fk
def tekshir(p, R, rmin=0.55, rmax=0.85):
    rho = sg_ik(p, R); return rho, bool(np.all((rho >= rmin) & (rho <= rmax)))
if __name__ == '__main__':
    rho0, _ = tekshir(np.array([0, 0, H0]), np.eye(3)); print('uy holati:', rho0.round(4))
    assert np.allclose(rho0, 0.6753, atol=1e-4)
    p = np.array([0.05, -0.03, 0.65]); R = rpy(*np.radians([5, -3, 10]))
    rho, ok = tekshir(p, R); print('rho =', rho.round(4), 'yo\'l chegarasida:', ok); assert ok
    h = []; pp, RR = sg_fk(rho, np.array([0, 0, H0]), np.eye(3), hist=h)
    print('qoldiq:', ['%.1e' % v for v in h]); assert np.allclose(pp, p) and np.allclose(RR, R)
    # o'zgarmas yo'nalishdagi holat ishchi fazosi kesimi
    for z in (0.60, 0.70, 0.80):
        g = np.linspace(-0.4, 0.4, 81); n = sum(tekshir(np.array([x, y, z]), np.eye(3))[1] for x in g for y in g)
        print(f'z={z:.2f} m: kesim yuzasi ~ {n * (g[1]-g[0])**2:.3f} m^2')
    print('barcha sinovlar o\'tdi')

def chizma():
    """Platformaning berilgan holati."""
    import matplotlib.pyplot as plt
    Q = np.array([p + R @ b for b in BS]); fig = plt.figure(figsize=(6.5, 6)); ax = fig.add_subplot(projection="3d")
    for X, c in ((AS, "black"), (Q, "tab:orange")): Y = np.vstack([X, X[:1]]); ax.plot(*Y.T, color=c, lw=3)
    for a, q, uz in zip(AS, Q, rho): ax.plot(*np.array([a, q]).T, "o-", color="tab:blue", lw=3); ax.text(*((a + q) / 2), f"{uz:.3f}", fontsize=8)
    ax.set_title("tayanch uzunliklari, m"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_zlabel("z, m")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
