"""7.2-paragraf. 3xRPR: teskari (7.6) va to'g'ri (7.8) kinematika, yig'ilish rejimlari."""
import numpy as np
from parallel import rpr_ik, rpr_fk, rpr_all_fk, rpr_Jinv
if __name__ == '__main__':
    x = np.array([0.40, 0.30, np.radians(10)]); rho = rpr_ik(x)
    print('tayanch uzunliklari:', rho.round(4)); assert np.allclose(rho, [0.4491, 0.4906, 0.3776], atol=1e-4)
    h = []; xs = rpr_fk(rho, [0.35, 0.25, 0.0], hist=h)
    print(' k     px       py      phi, grad   |r|')
    for k, (xk, r) in enumerate(h): print(f'{k:2d} {xk[0]:8.5f} {xk[1]:8.5f} {np.degrees(xk[2]):10.4f}  {r:.2e}')
    assert np.allclose(xs, x, atol=1e-10) and len(h) <= 6
    S = rpr_all_fk(rho)
    print('haqiqiy yig\'ilish rejimlari:', len(S))
    for s in S:
        print('  ', s[:2].round(4), round(np.degrees(s[2]), 2), 'det J_inv =', round(np.linalg.det(rpr_Jinv(s)), 4))
        assert np.allclose(rpr_ik(s), rho, atol=1e-9)
    assert len(S) >= 2
    print('barcha sinovlar o\'tdi')

def chizma():
    """Bir xil tayanch uzunliklariga mos yig'ilish rejimlari."""
    import matplotlib.pyplot as plt
    from parallel import A3, B3, rot2
    fig, ax = plt.subplots(1, len(S), figsize=(4 * len(S), 4.2), sharex=True, sharey=True)
    for ax_i, s in zip(np.atleast_1d(ax), S):
        P = np.array([s[:2] + rot2(s[2]) @ b for b in B3])
        ax_i.fill(P[:, 0], P[:, 1], color="tab:orange", alpha=0.6)
        for a, p in zip(A3, P): ax_i.plot([a[0], p[0]], [a[1], p[1]], "o-", color="tab:blue", lw=3)
        ax_i.plot(A3[:, 0], A3[:, 1], "ks"); ax_i.set_aspect("equal"); ax_i.set_title(f"phi = {np.degrees(s[2]):.1f} grad"); ax_i.set_xlabel("x, m")
    np.atleast_1d(ax)[0].set_ylabel("y, m")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
