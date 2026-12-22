"""9.7-paragraf. Robot siklini tahlil qilish: aniq nuqtalar va silliq o'tish (zona) (9.33)-(9.35)."""
import numpy as np
from traj import trap_time

# (nomi, turi, masofa, v, a) -- LIN: m, m/s, m/s^2; PTP: rad, rad/s, rad/s^2; WAIT: s
SIKL = [('yaqinlashish', 'LIN', 0.10, 1.0, 5.0), ('ushlash', 'WAIT', 0.30), ('ko\'tarilish', 'LIN', 0.10, 1.0, 5.0),
        ('ko\'chirish', 'PTP', np.radians(120), 3.0, 10.0), ('tushish', 'LIN', 0.10, 1.0, 5.0), ('qo\'yish', 'WAIT', 0.20),
        ('ko\'tarilish', 'LIN', 0.10, 1.0, 5.0), ('qaytish', 'PTP', np.radians(120), 3.0, 10.0), ('signal kutish', 'WAIT', 0.20)]
ZONA = [(2, 3), (3, 4), (6, 7)]          # silliq o'tiladigan juft harakatlar (kutishdan oldin emas)

def seg_time(m):
    return m[2] if m[1] == 'WAIT' else trap_time(*m[2:])

def acc_time(m):
    """Tezlanish (sekinlashish) bosqichi davomiyligi."""
    d, v, a = m[2:]; v = min(v, np.sqrt(d * a)); return v / a

def cycle(zona=False):
    T = sum(seg_time(m) for m in SIKL)
    if zona: T -= sum((acc_time(SIKL[i]) + acc_time(SIKL[j])) / 2 for i, j in ZONA)     # (9.35)
    return T

def capacity(Tc, oee=0.80):
    return 3600 / Tc * oee                                                           # (9.34)

if __name__ == '__main__':
    for m in SIKL: print(f'{m[0]:14s} {m[1]:4s} {seg_time(m):.3f} s')
    T1, T2 = cycle(), cycle(True)
    print(f'aniq nuqtalar: {T1:.3f} s -> {capacity(T1):.0f} dona/soat;  zona bilan: {T2:.3f} s -> {capacity(T2):.0f} dona/soat ({100*(1-T2/T1):.0f} % tez)')
    assert np.isclose(T1, 3.828, atol=1e-3) and np.isclose(T2, 3.166, atol=1e-3)
    assert round(capacity(T1)) == 752 and round(capacity(T2)) == 910
    takt = 3600 / 900; print(f'talab 900 dona/soat: takt {takt:.2f} s, OEE hisobga olingan ruxsat {takt*0.8:.2f} s')
    assert T1 > takt * 0.8 > T2
    print("barcha sinovlar o'tdi")
