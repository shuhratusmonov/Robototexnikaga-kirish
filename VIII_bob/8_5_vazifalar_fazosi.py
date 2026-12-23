"""8.5-paragraf. Vazifalar fazosidagi va cheklangan dinamika (8.36)-(8.44)."""
import numpy as np
from dyn import lagrange_2r, P2R

L1, L2 = P2R['L1'], P2R['L2']

def jac(th):
    s1, c1, s12, c12 = np.sin(th[0]), np.cos(th[0]), np.sin(th[0] + th[1]), np.cos(th[0] + th[1])
    return np.array([[-L1 * s1 - L2 * s12, -L2 * s12], [L1 * c1 + L2 * c12, L2 * c12]])

def Lam(th):
    """(8.38): effektiv massa matritsasi."""
    M = lagrange_2r(th, [0, 0])[0]; J = jac(th)
    return np.linalg.inv(J @ np.linalg.solve(M, J.T))

def m_dir(th, u):
    """(8.39): u yo'nalishidagi effektiv massa."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    return 1 / (u @ np.linalg.inv(Lam(th)) @ u)

def v_max(mR, mH=0.6, k=75e3, F=280.0):
    """(8.40): o'tkinchi kontaktda ruxsat etilgan tezlik (kaft, ISO/TS 15066 qiymatlari)."""
    mu = 1 / (1 / mH + 1 / mR); return F / np.sqrt(mu * k)

if __name__ == '__main__':
    print('theta       l_min    l_max    m_x     m_y')
    for t in ([30, 90], [30, 45], [0, 120], [30, 10]):
        th = np.radians(t); ev = np.linalg.eigvalsh(Lam(th))
        print(t, ev.round(3), round(m_dir(th, [1, 0]), 3), round(m_dir(th, [0, 1]), 3))
    th = np.radians([30, 45])
    assert np.isclose(m_dir(th, [1, 0]), 1.647, atol=1e-3) and np.isclose(m_dir(th, [0, 1]), 9.940, atol=1e-3)
    print('v_max: x %.2f m/s, y %.2f m/s' % (v_max(m_dir(th, [1, 0])), v_max(m_dir(th, [0, 1]))))
    assert np.isclose(v_max(m_dir(th, [1, 0])), 1.54, atol=0.01)
    # cheklangan dinamika: devor x = const
    M, c, g = lagrange_2r(th, [0, 0]); J = jac(th); A = J[:1]
    tau = g + A.T @ [30.0]
    Mi = np.linalg.inv(M)
    lam = np.linalg.solve(A @ Mi @ A.T, A @ Mi @ (tau - g)); dd = Mi @ (tau - g - A.T @ lam)     # (8.43)
    assert np.allclose(lam, 30) and np.allclose(dd, 0); print('statik: tau =', tau.round(2), ' lambda =', lam)
    tau2 = tau + [3, 1]
    lam = np.linalg.solve(A @ Mi @ A.T, A @ Mi @ (tau2 - g)); dd = Mi @ (tau2 - g - A.T @ lam)
    print('qo\'shimcha moment bilan: lambda = %.2f N, dd = %s, uch tezlanishi %s' % (lam[0], dd.round(3), (J @ dd).round(3)))
    assert np.isclose(lam[0], 27.815, atol=1e-3) and abs((J @ dd)[0]) < 1e-12
    P = np.eye(2) - A.T @ np.linalg.solve(A @ Mi @ A.T, A @ Mi)                               # (8.44)
    assert np.linalg.matrix_rank(P) == 1 and np.allclose(P @ A.T, 0)
    print("barcha sinovlar o'tdi")

def chizma():
    """Effektiv massa: yo'nalishga bog'liqligi va robot holati."""
    import matplotlib.pyplot as plt
    a = np.linspace(0, 2 * np.pi, 361)
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    for t in ([30, 90], [30, 45], [0, 120]):
        ax.plot(a, [m_dir(np.radians(t), [np.cos(b), np.sin(b)]) for b in a], label=f"theta = ({t[0]}°, {t[1]}°)")
    ax.set_title("effektiv massa, kg (burchak - harakat yo'nalishi)"); ax.legend(loc="lower right", bbox_to_anchor=(1.15, -0.1)); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
