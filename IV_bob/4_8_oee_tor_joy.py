"""4.8-paragraf. OEE yo'qotishlari (4.27)-(4.28), tor joy (4.29) va Littl qonuni (4.30)."""
import numpy as np
def oee(T_plan, T_stop, ideal_ct, n_total, n_good):              # (4.27)-(4.28)
    T_run = T_plan - T_stop; A = T_run / T_plan; P = ideal_ct * n_total / T_run; Q = n_good / n_total
    return A, P, Q, A * P * Q
if __name__ == '__main__':
    A, P, Q, O = oee(T_plan=450 * 60, T_stop=52 * 60, ideal_ct=20.0, n_total=1050, n_good=1018)
    print('A=%.3f P=%.3f Q=%.3f OEE=%.3f' % (A, P, Q, O))
    yuqot = {"to'xtashlar": (1 - A), 'tezlik': A * (1 - P), 'sifat': A * P * (1 - Q)}
    for k, v in yuqot.items(): print(f'  {k}: {100*v:.1f} %')
    ct = {'payvandlash': 52.0, 'robotli kesish': 61.0, "yig'ish": 47.0}; oee_s = {'payvandlash': 0.85, 'robotli kesish': 0.78, "yig'ish": 0.90}
    eff = {k: ct[k] / oee_s[k] for k in ct}; b = max(eff, key=eff.get)
    TH = 3600 / eff[b]; print('tor joy:', b, 'samarali sikl %.1f s, liniya unumdorligi %.1f dona/soat' % (eff[b], TH))   # (4.29)
    WIP = 14; print("Littl qonuni: o'tish vaqti %.2f soat" % (WIP / TH))  # (4.30)
    assert b == 'robotli kesish'
    print('barcha sinovlar o\'tdi')

def chizma():
    """OEE yo'qotishlari va liniyadagi tor joy."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5)); q = 1.0
    ax1.bar("reja vaqti", 100, color="gray")
    for k, v in yuqot.items(): ax1.bar(k, 100 * v, bottom=100 * (q - v), color="tab:red"); ax1.text(k, 100 * q + 1, f"-{100 * v:.1f}", ha="center"); q -= v
    ax1.bar("OEE", 100 * O, color="tab:green"); ax1.text("OEE", 100 * O + 1, f"{100 * O:.1f}", ha="center"); ax1.set_ylabel("%"); ax1.set_ylim(0, 108)
    ax2.bar_label(ax2.bar(list(eff), list(eff.values()), color=["tab:red" if k == b else "tab:blue" for k in eff]), fmt="%.1f")
    ax2.set_title("samarali sikl vaqti (qizil - tor joy)"); ax2.set_ylabel("s")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
