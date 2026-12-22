"""6.7-paragraf. Qayta sozlash (SMED) va iqtisodiy partiya: (6.29)-(6.31)."""
import numpy as np
def Q_opt(D, S, H):                                              # (6.30)
    return np.sqrt(2 * D * S / H)
def tahlil(tc_min, Dv=70000, k=6, c_h=320.0, H=1.8, ts=22.0, T_mav=4000 * 3600 * 0.9):
    S = tc_min / 60 * c_h + 25.0                                 # (6.31): to'xtash + sinov detali
    Q = Q_opt(Dv, S, H); n = k * Dv / Q                          # har bir tur uchun Q*
    T_prod = T_mav - n * tc_min * 60                             # (6.29)
    yuk = k * Dv * ts / T_prod; xar = n * S + k * Q / 2 * H
    return S, Q, n, T_prod, yuk, xar
if __name__ == '__main__':
    for tc in (45, 12):
        S, Q, n, Tp, yuk, xar = tahlil(tc)
        print(f't_c={tc} min: S={S:.0f} $, Q*={Q:.0f} dona, sozlashlar {n:.0f}/yil, yuklanish {yuk:.3f}, xarajat {xar:.0f} $/yil')
    S1, Q1, *_ , x1 = tahlil(45); S2, Q2, *_ , x2 = tahlil(12)
    assert Q2 < Q1 and x2 < x1 and abs(Q1 / Q2 - np.sqrt(S1 / S2)) < 1e-9
    print('yillik tejam', round(x1 - x2), '$; zaxira kamayishi', round((Q1 - Q2) / 2), 'dona (o\'rtacha)')
    print('barcha sinovlar o\'tdi')
