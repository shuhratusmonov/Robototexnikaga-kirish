"""1.7-paragraf. Raqamli yetuklik indeksi (1.22) va mehnat unumdorligi (1.23)."""
import numpy as np
YON = ['strategiya va boshqaruv', 'jarayonlar va standartlar', 'texnologiya va uskuna', "ma'lumotlar va IT/OT", 'xodimlar va kompetensiya', 'xavfsizlik va sifat']
W = np.array([0.20, 0.20, 0.15, 0.15, 0.20, 0.10])
HOZIR = np.array([2, 2, 3, 1, 2, 3]); MAQSAD = np.array([4, 3, 4, 3, 4, 4])
def indeks(s, w=W): return float(w @ s / 5)                    # (1.22)
if __name__ == '__main__':
    print('hozirgi indeks %.2f, maqsad %.2f' % (indeks(HOZIR), indeks(MAQSAD)))
    g = W * (MAQSAD - HOZIR); o = np.argsort(-g)
    for i in o: print(f'  {YON[i]:28s} farq {MAQSAD[i]-HOZIR[i]}  vaznli {g[i]:.2f}')
    Q0, L0, Q1, L1 = 120000, 40, 150000, 34                     # (1.23)
    p0, p1 = Q0 / L0, Q1 / L1; print('unumdorlik', p0, round(p1), 'o\'sish %', round(100 * (p1 / p0 - 1), 1))
    assert abs(indeks(HOZIR) - 0.42) < 1e-9
    print('barcha sinovlar o\'tdi')
