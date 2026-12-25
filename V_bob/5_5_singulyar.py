"""5.5-paragraf. Singulyarliklar: (5.22)-(5.24), 5.5- va 5.7-jadvallar."""
import numpy as np
from kin import jacobian_body, jacobian_space, Ad, Tinv
from robot6 import M, S

L1, L2 = 0.40, 0.30
B = [Ad(Tinv(M)) @ s for s in S]

def th2_dot_radial(t2, v=0.2):                                         # (5.23)
    r = np.sqrt(L1**2 + L2**2 + 2*L1*L2*np.cos(t2))
    return r, -r*v / (L1*L2*np.sin(t2))

if __name__ == '__main__':
    print('5.5-jadval')
    for d in (60, 30, 10, 5, 2, 1):
        r, w = th2_dot_radial(np.radians(d))
        print(f'{d:3d}  r={r:.4f}  detJ={L1*L2*np.sin(np.radians(d)):.4f}  |th2_dot|={abs(w):.2f}')
    assert abs(th2_dot_radial(np.radians(5))[1]) > 13
    print('5.7-jadval')
    for t5 in (-90, -30, -10, -5, -1):
        Jb = jacobian_body(B, np.radians([30, -60, 90, -120, t5, 0]))
        sig = np.linalg.svd(Jb, compute_uv=False)                      # (5.24)
        dth = np.linalg.solve(Jb, [0.5, 0, 0, 0, 0, 0])
        print(f'{t5:4d}  sigma6={sig[-1]:.4f}  max|dth|={np.abs(dth).max():.2f}')
    for name, t in [('bilak', [30, -60, 90, -120, 0, 0]), ('tirsak', [30, -60, 0, -30, -90, 0]),
                    ('nol holat', [0, 0, 0, 0, 0, 0])]:
        J = jacobian_space(S, np.radians(t))
        U, sig, Vt = np.linalg.svd(J)
        print(name, 'rang =', np.linalg.matrix_rank(J, 1e-8), ' yo\'qolgan yo\'nalish u6 =', U[:, -1].round(3))
        assert np.linalg.matrix_rank(J, 1e-8) == 5                     # (5.22)
    # yelka singulyarligi: 5- va 6-o'qlar kesishgan nuqta 1-o'qdan o'tib, 2-o'qqa parallel tekislikka tushadi
    f = lambda t2: np.linalg.svd(jacobian_space(S, [0, t2, np.pi/2, 0, -np.pi/2, 0]), compute_uv=False)[-1]
    ts = np.linspace(-np.pi, 0, 1801); k = np.argmin([f(t) for t in ts])
    print('yelka singulyarligi: theta2 ~', np.degrees(ts[k]).round(1), 'grad, sigma_min =', f(ts[k]).round(5))
    assert f(ts[k]) < 1e-3
    print("barcha sinovlar o'tdi")

def chizma():
    """Singulyarlik yaqinida bo'g'im tezligining o'sishi."""
    import matplotlib.pyplot as plt
    d = np.linspace(1, 90, 500); r, w = th2_dot_radial(np.radians(d))
    fig, ax = plt.subplots(figsize=(7, 4.5)); ax.semilogy(d, np.abs(w))
    q = np.array([60, 30, 10, 5, 2, 1]); ax.semilogy(q, np.abs(th2_dot_radial(np.radians(q))[1]), "ro", label="5.5-jadval nuqtalari")
    ax.invert_xaxis(); ax.set_xlabel("theta2, grad (0 - qo'l to'liq yozilgan)"); ax.set_ylabel("|theta2_dot|, rad/s"); ax.legend()
    ax.set_title("ishchi organ 0,2 m/s tezlik bilan radial harakatlanganda")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
