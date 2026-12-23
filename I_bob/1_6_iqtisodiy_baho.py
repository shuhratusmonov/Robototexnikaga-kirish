"""1.6-paragraf. Robotlashtirish loyihasining texnik-iqtisodiy ko'rsatkichlari: (1.18)-(1.21)."""
import numpy as np
INV = {'robot va kontroller': 62000, 'ushlagich (EOAT)': 14000, 'xavfsizlik to\'siqlari va datchiklar': 18000,
       'konveyer va paddon stansiyasi': 38000, 'loyihalash va integratsiya': 30000,
       'o\'qitish': 6000, 'ishga tushirish va FAT/SAT': 12000}
def cash(p):
    labor = p['ishchi'] * p['ish_haqi']; benefit = labor + p['sifat'] + p['qoshimcha']
    return benefit - p['xizmat'] - p['energiya']
def npv(I0, cf, r, N, S=0.0):                                   # (1.19)
    t = np.arange(1, N + 1)
    return -I0 + np.sum(cf / (1 + r) ** t) + S / (1 + r) ** N
def irr(I0, cf, N, S=0.0):                                      # (1.20)
    lo, hi = -0.9, 2.0
    for _ in range(200):
        m = (lo + hi) / 2
        if npv(I0, cf, m, N, S) > 0: lo = m
        else: hi = m
    return m
def disc_payback(I0, cf, r, N):
    acc = -I0
    for t in range(1, N + 1):
        prev = acc; acc += cf / (1 + r) ** t
        if acc >= 0: return t - 1 + (-prev) / (acc - prev)
    return np.inf
BASE = dict(ishchi=4, ish_haqi=7800, sifat=9000, qoshimcha=16000, xizmat=4800, energiya=2700)
if __name__ == '__main__':
    I0 = sum(INV.values()); cf = cash(BASE); r, N = 0.16, 8; S = 0.10 * INV['robot va kontroller']
    print('investitsiya', I0, ' yillik sof oqim', cf)
    print('oddiy qoplanish', round(I0 / cf, 2), 'yil')                           # (1.18)
    print('NPV', round(npv(I0, cf, r, N, S)), ' IRR %', round(100 * irr(I0, cf, N, S), 1),
          ' diskont. qoplanish', round(disc_payback(I0, cf, r, N), 2))
    tco = I0 + N * (BASE['xizmat'] + BASE['energiya']) - S                     # (1.21), diskontsiz
    print('TCO (diskontsiz)', tco)
    # sezgirlik: har bir omil +-20 %
    for k in ('ish_haqi', 'qoshimcha', 'sifat', 'xizmat'):
        res = []
        for f in (0.8, 1.2):
            p = dict(BASE); p[k] *= f; res.append(round(npv(I0, cash(p), r, N, S)))
        print('  ', k, res)
    for f in (0.8, 1.2): print('   investitsiya', round(npv(I0 * f, cf, r, N, S)))
    for rr in (0.12, 0.20): print('   stavka', rr, round(npv(I0, cf, rr, N, S)))
    assert abs(npv(I0, cf, irr(I0, cf, N, S), N, S)) < 1e-6
    print('barcha sinovlar o\'tdi')

def chizma():
    """Jamlangan pul oqimi: oddiy va diskontlangan."""
    import matplotlib.pyplot as plt
    yil = np.arange(N + 1)
    oddiy = -I0 + cf * yil
    disk = -I0 + np.r_[0, np.cumsum(cf / (1 + r) ** yil[1:])]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(yil, oddiy / 1000, "o--", color="gray", label="diskontlanmagan")
    ax.bar(yil, disk / 1000, color=["tab:red" if v < 0 else "tab:green" for v in disk], alpha=0.7, label="diskontlangan (16 %)")
    ax.axhline(0, color="black", lw=1)
    ax.set_title("Jamlangan pul oqimi (qoldiq qiymatsiz)")
    ax.set_xlabel("yil"); ax.set_ylabel("ming $"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
