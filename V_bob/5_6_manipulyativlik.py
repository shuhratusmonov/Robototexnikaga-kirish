"""5.6-paragraf. Manipulyativlik va kuch ellipsoidlari: (5.25)-(5.28)."""
import numpy as np
from kin import fk_space, jacobian_body, Ad, Tinv
from robot6 import M, S

L1, L2 = 0.40, 0.30

def J2R(t1, t2):
    return np.array([[-L1*np.sin(t1) - L2*np.sin(t1+t2), -L2*np.sin(t1+t2)],
                     [ L1*np.cos(t1) + L2*np.cos(t1+t2),  L2*np.cos(t1+t2)]])

def measures(J):
    lam = np.linalg.eigvalsh(J @ J.T)                                  # (5.25)
    return np.sqrt(lam), np.sqrt(lam[-1]/lam[0]), lam[-1]/lam[0], np.sqrt(np.prod(lam))   # (5.26), (5.27)

if __name__ == '__main__':
    for t2 in (90, 30, 135):
        ax_, mu1, mu2, mu3 = measures(J2R(0, np.radians(t2)))
        print(f'theta2={t2}: yarim o\'qlar {ax_.round(3)}, mu1={mu1:.2f}, mu2={mu2:.2f}, mu3={mu3:.3f}')
        assert np.isclose(mu3, L1*L2*abs(np.sin(np.radians(t2))))
        print('   kuch ellipsi yarim o\'qlari:', (1/ax_).round(3))           # (5.28)
    ts = np.linspace(0.01, np.pi - 0.01, 5000)
    k = np.argmin([measures(J2R(0, t))[1] for t in ts])
    print('eng kichik mu1:', np.degrees(ts[k]).round(1), 'grad')
    assert abs(np.degrees(ts[k]) - 135) < 1
    L2s = L1 / np.sqrt(2)                                              # izotrop loyiha
    Ji = np.array([[-L2s*np.sin(3*np.pi/4), -L2s*np.sin(3*np.pi/4)], [L1 + L2s*np.cos(3*np.pi/4), L2s*np.cos(3*np.pi/4)]])
    assert np.isclose(np.linalg.cond(Ji), 1.0)
    B = [Ad(Tinv(M)) @ s for s in S]
    for t in ([30, -60, 90, -120, -90, 0], [30, -30, 20, -80, -90, 0]):
        th = np.radians(t); T = fk_space(M, S, th)
        Jv = T[:3, :3] @ jacobian_body(B, th)[3:]
        print('kobot', t, 'J_v: mu1 =', round(measures(Jv)[1], 2))
    print("barcha sinovlar o'tdi")

def chizma():
    """Uch konfiguratsiyadagi tezlik va kuch ellipslari."""
    import matplotlib.pyplot as plt
    a = np.linspace(0, 2 * np.pi, 200); doira = np.vstack([np.cos(a), np.sin(a)])
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.8), sharex=True, sharey=True)
    for ax_i, t2 in zip(ax, (30, 90, 135)):
        q = np.radians(t2); J = J2R(0, q); E = np.array([L1, 0]); U = E + L2 * np.array([np.cos(q), np.sin(q)])
        ax_i.plot([0, E[0], U[0]], [0, E[1], U[1]], "o-", color="gray", lw=4)
        v = U[:, None] + 0.4 * J @ doira; f = U[:, None] + 0.02 * np.linalg.inv(J).T @ doira
        ax_i.plot(*v, color="tab:blue", label="tezlik"); ax_i.plot(*f, color="tab:red", ls="--", label="kuch")
        ax_i.set_aspect("equal"); ax_i.set_title(f"theta2 = {t2} grad, mu1 = {measures(J)[1]:.2f}"); ax_i.set_xlabel("x, m")
    ax[0].set_ylabel("y, m"); ax[0].legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
