"""2.7-paragraf. Takt vaqti, yuk tekshiruvi, AHP va TOPSIS: (2.12)-(2.18)."""
import numpy as np
RI = {3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32}
def ahp(A):                                                      # (2.15)-(2.16)
    w, V = np.linalg.eig(A); k = np.argmax(w.real); lam = w[k].real
    v = np.abs(V[:, k].real); v /= v.sum(); n = len(A)
    CI = (lam - n) / (n - 1); return v, lam, CI, CI / RI[n]
def topsis(X, w, benefit):                                       # (2.18)
    R = X / np.linalg.norm(X, axis=0); V = R * w
    best = np.where(benefit, V.max(0), V.min(0)); worst = np.where(benefit, V.min(0), V.max(0))
    dp = np.linalg.norm(V - best, axis=1); dm = np.linalg.norm(V - worst, axis=1)
    return dm / (dp + dm)
KRIT = ['TCO', 'qamrov', 'yuk zaxirasi', 'aniqlik', 'xavfsizlik/joy', 'servis']
A = np.array([[1, 2, 3, 4, 2, 3], [1/2, 1, 2, 3, 1, 2], [1/3, 1/2, 1, 2, 1/2, 1],
              [1/4, 1/3, 1/2, 1, 1/3, 1/2], [1/2, 1, 2, 3, 1, 2], [1/3, 1/2, 1, 2, 1/2, 1]])
# muqobillar: TCO ming $, qamrov %, yuk zaxirasi koeff., takrorlanuvchanlik mm, joy m^2, servis ball
X = np.array([[86, 78, 1.25, 0.02, 9.5, 8], [94, 100, 2.08, 0.03, 10.5, 9], [88, 100, 2.08, 0.05, 6.0, 7]], float)
BEN = np.array([False, True, True, False, False, True])
if __name__ == '__main__':
    T_av = 2 * 7.5 * 3600 * 0.90; D = 1800                     # (2.12)
    takt = T_av / D; print('takt vaqti', round(takt, 1), 's')
    tc = 21.0; print('kerakli robotlar', int(np.ceil(tc / takt)))   # (2.13)
    m, L, Mmax = 4.8, 0.12, 12.0                                # (2.14) bilak momenti
    M = m * 9.81 * L; print('bilak momenti', round(M, 2), 'N*m, ruxsat', Mmax); assert M < Mmax
    w, lam, CI, CR = ahp(A); print('AHP vaznlar', dict(zip(KRIT, w.round(3))), 'lam', round(lam, 3), 'CR', round(CR, 3))
    assert CR < 0.10
    N = np.where(BEN, X / X.max(0), X.min(0) / X)               # normallash
    S = N @ w; print('vaznli ball', S.round(3))                 # (2.17)
    C = topsis(X, w, BEN); print('TOPSIS', C.round(3))
    print('barcha sinovlar o\'tdi')

def chizma():
    """Mezonlar vaznlari va robotlar ballari."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.barh(KRIT[::-1], w[::-1], color="tab:blue"); ax1.set_title("AHP vaznlari"); ax1.set_xlabel("vazn")
    k = np.arange(len(S))
    for d, v, nom in ((-0.2, S, "vaznli ball"), (0.2, C, "TOPSIS")):
        ax2.bar_label(ax2.bar(k + d, v, 0.4, label=nom), fmt="%.3f", fontsize=8)
    ax2.set_xticks(k); ax2.set_xticklabels([f"{i}-robot" for i in k + 1]); ax2.set_ylim(0, 1.15); ax2.set_title("muqobillar"); ax2.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
