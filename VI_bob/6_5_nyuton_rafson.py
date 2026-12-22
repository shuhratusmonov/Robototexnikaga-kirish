"""6.5-paragraf. Nyuton-Rafson usuli: (6.17)-(6.22), 6.8-6.9-jadvallar, 6.7-rasm."""
import numpy as np
from kin import ik_body, fk_space, fk_body, jacobian_body, log6, Ad, Tinv
from robot6 import M, S
from ik_planar import fk_2R, wrap, L1, L2

def J2(t):
    return np.array([[-L1*np.sin(t[0]) - L2*np.sin(t.sum()), -L2*np.sin(t.sum())],
                     [ L1*np.cos(t[0]) + L2*np.cos(t.sum()),  L2*np.cos(t.sum())]])

def nr_2R(xd, th0, kmax=8, tol=1e-10):                               # (6.17)
    th = np.radians(th0).astype(float); hist = []
    for k in range(kmax + 1):
        e = xd - fk_2R(*th); hist.append((k, np.degrees(th).copy(), np.linalg.norm(e)))
        if np.linalg.norm(e) < tol: break
        th = th + np.linalg.solve(J2(th), e)
    return th, hist

def ik_body_dls(Blist, M, Tsd, th0, lam=0.01, ew=1e-3, ev=1e-4, kmax=100):   # (6.22)
    th = np.array(th0, float)
    for k in range(kmax):
        Vb = log6(Tinv(fk_body(M, Blist, th)) @ Tsd)
        if np.linalg.norm(Vb[:3]) < ew and np.linalg.norm(Vb[3:]) < ev: return th, True, k
        J = jacobian_body(Blist, th)
        th = th + J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), Vb)
    return th, False, kmax

if __name__ == '__main__':
    xd = np.array([0.5, 0.3])
    for th0 in ([0, 30], [90, -30], [0, 1]):
        th, hist = nr_2R(xd, th0)
        print('theta0 =', th0)
        for k, t, e in hist: print(f'   {k}  {t.round(4)}  {e:.2e}')
    th, hist = nr_2R(xd, [0, 30]); assert len(hist) == 6 and np.allclose(np.degrees(th), [2.4773, 67.9757], atol=1e-4)
    B = [Ad(Tinv(M)) @ s for s in S]
    Tsd = fk_space(M, S, np.radians([30, -60, 90, -120, -90, 0]))
    log = []; th, ok = ik_body(B, M, Tsd, np.radians([20, -50, 80, -110, -80, 10]), log=log)
    for k, t, ew, ev in log: print(k, np.degrees(t).round(2), f'{ew:.2e} {ev:.2e}')
    assert ok and len(log) == 4
    th, ok = ik_body(B, M, Tsd, np.zeros(6), kmax=40)
    print('nol holatdan:', ok, np.degrees(wrap(th)).round(2)); assert ok and np.allclose(fk_body(M, B, th), Tsd, atol=1e-3)
    rng = np.random.default_rng(4); res = {'NR': [0, 0], 'DLS': [0, 0]}
    for _ in range(1000):
        t = rng.uniform(-np.pi, np.pi, 6); T = fk_space(M, S, t); t0 = t + rng.normal(0, 0.3, 6)
        _, ok1 = ik_body(B, M, T, t0, kmax=100); _, ok2, _ = ik_body_dls(B, M, T, t0)
        res['NR'][0] += ok1; res['DLS'][0] += ok2
    print('1000 nishondan muvaffaqiyat: NR =', res['NR'][0], ' DLS =', res['DLS'][0])
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        for th0 in ([0, 30], [90, -30], [0, 1]):
            _, h = nr_2R(xd, th0); ax.semilogy([x[0] for x in h], [max(x[2], 1e-16) for x in h], 'o-', label=str(th0))
        ax.legend(); ax.set_xlabel('k'); ax.set_ylabel('xatolik, m'); fig.savefig('6_5_yaqinlashish.png', dpi=150)
    except ImportError:
        pass
    print("barcha sinovlar o'tdi")
