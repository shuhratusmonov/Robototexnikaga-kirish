"""5.7-paragraf. Reduktor resursi (5.29)-(5.30), tayyorlik (5.31)-(5.32), quvvat va energiya (5.33)-(5.34)."""
import numpy as np
REJIM = np.array([  # moment N*m, tezlik ayl/min, vaqt ulushi
    [620, 12, 0.25], [380, 18, 0.35], [150, 6, 0.40]])
def t_eq(R, p=10/3):                                             # (5.29)
    T, n, t = R.T; return (np.sum(n * t * np.abs(T) ** p) / np.sum(n * t)) ** (1 / p), np.sum(n * t) / np.sum(t)
def resurs(Teq, Nm, K=6000, T0=700, N0=15):                     # (5.30)
    return K * (N0 / Nm) * (T0 / Teq) ** (10 / 3)
if __name__ == '__main__':
    Teq, Nm = t_eq(REJIM); L = resurs(Teq, Nm)
    print('ekvivalent moment %.1f N*m, o\'rtacha tezlik %.2f ayl/min, resurs %.0f soat' % (Teq, Nm, L))
    print('ikki smena (4000 soat/yil):', round(L / 4000, 1), 'yil')
    L2 = resurs(t_eq(REJIM * [1.2, 1, 1])[0], Nm); print('moment +20 %: resurs', round(L2), 'soat, nisbat', round(L2 / L, 3))
    assert abs(L2 / L - 1.2 ** (-10 / 3)) < 1e-9
    # katak tayyorligi: ketma-ket elementlar
    MTBF = {'robot': 50000, 'ushlagich': 2000, 'ko\'rish tizimi': 8000, 'konveyer': 5000, 'PLC va xavfsizlik': 20000}
    MTTR = {'robot': 6, 'ushlagich': 1.0, 'ko\'rish tizimi': 2.0, 'konveyer': 1.5, 'PLC va xavfsizlik': 2.0}
    lam = {k: 1 / v for k, v in MTBF.items()}; L_s = sum(lam.values()); MTBF_s = 1 / L_s
    MTTR_s = sum(lam[k] * MTTR[k] for k in MTBF) / L_s; A = MTBF_s / (MTBF_s + MTTR_s)   # (5.31)
    print('katak MTBF %.0f soat, MTTR %.2f soat, tayyorlik %.5f' % (MTBF_s, MTTR_s, A))
    print('8 soatlik smenada buzilmaslik ehtimolligi %.4f' % np.exp(-8 / MTBF_s))           # (5.32)
    print('yillik kutiladigan to\'xtashlar (4000 soat):', round(4000 / MTBF_s, 2), 'marta,', round(4000 * (1 - A), 1), 'soat')
    # energiya: o'rtacha mexanik quvvat (5.33) va yillik energiya (5.34)
    P_mex = 1.1; eta = 0.72; P_kut = 0.35; ulush = 0.65                                      # kVt
    E = 4000 * (ulush * P_mex / eta + (1 - ulush) * P_kut); print('yillik energiya %.0f kVt*soat' % E)
    print('barcha sinovlar o\'tdi')
