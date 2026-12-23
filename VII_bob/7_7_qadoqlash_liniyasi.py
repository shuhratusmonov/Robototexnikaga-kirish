"""7.7-paragraf. Delta robotli qadoqlash liniyasi: sikl (7.29), unumdorlik (7.30)-(7.31), kuzatish oynasi (7.32), Monte-Karlo."""
import numpy as np
def t_move(d, v, a):
    return d / v + v / a if d >= v * v / a else 2 * np.sqrt(d / a)
def delta_sikl(h=0.025, L=0.305, v=6.0, a=100.0, t_g=0.04):           # (7.29) 25-305-25 sikli (borish-qaytish)
    return 2 * (2 * t_move(h, v, a) + t_move(L, v, a)) + 2 * t_g
def simulyatsiya(n_rob, lam=200 / 60, vc=0.25, W=0.50, Ts=0.55, T=3600.0, seed=0):
    """Mahsulotlar Puasson oqimi; robotlar ketma-ket; har bir robot mahsulotni oynasida va bo'sh bo'lsa oladi."""
    rng = np.random.default_rng(seed); t = np.cumsum(rng.exponential(1 / lam, int(lam * T * 1.2)))
    t = t[t < T]; free = np.zeros(n_rob); olindi = 0
    for ta in t:
        for k in range(n_rob):
            t_in = ta + k * W / vc; t_out = t_in + W / vc - Ts / 2       # oynaga kirish/chiqish (ushlash oyna ichida)
            start = max(t_in, free[k])
            if start <= t_out:
                free[k] = start + Ts; olindi += 1; break
    return 1 - olindi / len(t), len(t)
if __name__ == '__main__':
    Ts = delta_sikl(); print('sikl vaqti %.3f s, nominal unumdorlik %.0f sikl/min' % (Ts, 60 / Ts))
    lam = 200 / 60; eta = 0.85
    n = int(np.ceil(lam / (eta / Ts))); print('kerakli robotlar (7.31):', n)
    print('kuzatish oynasi vaqti %.2f s >= Ts' % (0.50 / 0.25))
    for k in range(1, 6):
        m, N = simulyatsiya(k, Ts=Ts); print(f'{k} robot: o\'tkazib yuborilgan {100 * m:.2f} %  ({N} mahsulot)')
    assert simulyatsiya(4, Ts=Ts)[0] < simulyatsiya(2, Ts=Ts)[0]
    print('barcha sinovlar o\'tdi')

def chizma():
    """Robotlar soniga qarab o'tkazib yuborilgan mahsulotlar."""
    import matplotlib.pyplot as plt
    k = np.arange(1, 6); q = [100 * simulyatsiya(i, Ts=Ts)[0] for i in k]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar_label(ax.bar(k, q, color=["tab:green" if i == n else "tab:blue" for i in k]), fmt="%.2f")
    ax.set_xlabel(f"robotlar soni (yashil - (7.31) bo'yicha {n} ta)"); ax.set_ylabel("o'tkazib yuborilgan, %")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
