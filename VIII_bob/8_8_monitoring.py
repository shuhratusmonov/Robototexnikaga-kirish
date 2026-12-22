"""8.8-paragraf. Yukni aniqlash (8.55)-(8.56) va to'qnashuvni sezish chegarasi (8.57)-(8.58)."""
import numpy as np
from math import erf, sqrt

ANG = np.radians([-60, -30, 0, 20, 45, 70, 110, 150])                     # 8.10-jadval
TAU = np.array([10.42, 18.00, 20.59, 18.88, 14.38, 7.15, -5.94, -16.41])
m2, r2, L2, g = 5.0, 0.20, 0.40, 9.81
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))

def identify(ang=ANG, tau=TAU):
    Y = np.c_[g * np.cos(ang), np.ones_like(ang)]
    pi = np.linalg.solve(Y.T @ Y, Y.T @ tau)                                # (8.56)
    s2 = np.sum((tau - Y @ pi) ** 2) / (len(tau) - 2)
    return pi, np.sqrt(np.diag(s2 * np.linalg.inv(Y.T @ Y))), np.sqrt(s2)

def cost(k, Nc=4e5, n=20, cs=15, lam=6, dtau=12, sig=1.5, ct=8000):
    """(8.58): yillik kutilayotgan xarajat va uning tashkil etuvchilari."""
    pf = 1 - (1 - 2 * (1 - Phi(k))) ** n; pm = Phi(k - dtau / sig)
    return Nc * pf * cs + lam * pm * ct, Nc * pf, pm

if __name__ == '__main__':
    pi, se, s = identify()
    mp, se_mp = (pi[0] - m2 * r2) / L2, se[0] / L2
    print(f'pi1 = {pi[0]:.4f} +- {se[0]:.4f} kg*m, tau0 = {pi[1]:.3f} N*m, sigma = {s:.2f}; m_p = {mp:.3f} +- {se_mp:.3f} kg')
    assert np.isclose(mp, 2.517, atol=1e-3) and np.isclose(se_mp, 0.034, atol=1e-3)
    err = (mp - 1.0) * L2 * g; print(f'1,0 kg kiritilganda model xatosi {err:.2f} N*m ({100*err/(pi[0]*g):.0f} %)')
    print(' k    soxta/yil   xarajat   P_miss   zarar    jami')
    for k in (3, 4, 4.5, 5, 5.5, 6, 7):
        C, nf, pm = cost(k); print(f'{k:4.1f} {nf:10.2f} {nf*15:9.0f} {pm:8.4f} {6*pm*8000:7.0f} {C:8.0f}')
    ks = np.round(np.arange(3, 7.001, 0.05), 2); kbest = ks[np.argmin([cost(k)[0] for k in ks])]
    print('eng yaxshi k =', kbest); assert abs(kbest - 5.0) <= 0.1 and round(cost(5)[0]) == 134
    # qoldiq simulyatsiyasi: to'g'ri va noto'g'ri yuk ma'lumotlari bilan soxta signallar
    rng = np.random.default_rng(1); r = rng.normal(0, 1.5, 200000)
    print('soxta signallar (200 ming qaror): to\'g\'ri model', np.sum(abs(r) > 7.5), ', 6 N*m siljish bilan', np.sum(abs(r + 6) > 7.5))
    assert np.sum(abs(r + 6) > 7.5) > 1000
    print("barcha sinovlar o'tdi")
