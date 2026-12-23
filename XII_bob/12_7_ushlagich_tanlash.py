"""12.7-paragraf. Ushlagichni tanlash: kerakli kuchlarni tekshirish (12.12)-(12.13) va 5 yillik
egalik qiymati (TCO) (12.18): xarid + siqilgan havo + texnik xizmat + tushirib yuborish xarajati."""
import numpy as np
from grasp import grip_force, vacuum_force, G

m, a, S = 3.0, 10.0, 2.0                  # detal massasi (kg), eng katta tezlanish, xavfsizlik koef.
cyc, air_c, drop_c, Y = 1.2e6, 0.03, 150.0, 5    # sikl/yil, $/Nm3, bitta tushirish narxi $, yil
N_req = grip_force(m, a, 0.3, nf=2, S=S)                 # jag'lar, mu = 0,3
V_req = m * (G + a / 0.1) * S                            # so'rg'ich: og'irlik + siljish, moyli sirt mu = 0,1
V_cln = m * (G + a / 0.5) * S                            # yuvilgan sirt, mu = 0,5
V_cap = vacuum_force(60, 50, n=4)                        # 4 ta d = 50 mm, 60 kPa
print(f"jag'lar uchun kerak {N_req:.0f} N; vakuum: kerak {V_req:.0f} N (moyli), {V_cln:.0f} N (yuvilgan), mavjud {V_cap:.0f} N")
#           narx $, havo Nl/sikl, xizmat $/yil, tushirish / mln sikl, kuch N, massa kg
opts = {"pnevmatik jag'li": (900, 0.3, 100, 5, 300, 1.5),
        "vakuumli (4 so'rg'ich)": (700, 1.5, 192, 20, V_cap, 0.8),
        "elektr servo jag'li": (2500, 0.0, 50, 2, 250, 2.2)}
tco = {}
for k, (P, air, mnt, dr, F, mg) in opts.items():
    yr = cyc * air / 1000 * air_c + mnt + cyc / 1e6 * dr * drop_c
    tco[k] = P + Y * yr                                          # (12.18)
    ok = F >= (V_req if "vakuum" in k else N_req)
    print(f"{k:24s} kuch yetarli: {ok}, yuk {m + mg:.1f} kg, yillik {yr:7.1f} $, TCO = {tco[k]:8.0f} $")
assert abs(N_req - 198.1) < 0.1 and abs(V_cap - 471.2) < 0.1
assert abs(V_req - 658.9) < 0.1 and V_req > V_cap > V_cln
assert abs(tco["pnevmatik jag'li"] - 5954) < 1 and abs(tco["elektr servo jag'li"] - 4550) < 1
assert abs(tco["vakuumli (4 so'rg'ich)"] - 19930) < 1
print("barcha sinovlar o'tdi")

def chizma():
    """Besh yillik egalik qiymatining tarkibi."""
    import matplotlib.pyplot as plt
    nom = list(opts); past = np.zeros(len(nom)); fig, ax = plt.subplots(figsize=(8, 4.8))
    qism = {"xarid": [o[0] for o in opts.values()], "siqilgan havo": [Y * cyc * o[1] / 1000 * air_c for o in opts.values()],
            "texnik xizmat": [Y * o[2] for o in opts.values()], "tushirib yuborish": [Y * cyc / 1e6 * o[3] * drop_c for o in opts.values()]}
    for k, q in qism.items(): ax.bar(nom, q, bottom=past, label=k); past += np.array(q)
    for i, q in enumerate(past): ax.text(i, q + 200, f"{q:.0f} $", ha="center")
    ax.set_ylim(0, 22000); ax.set_ylabel("TCO, $ (5 yil)"); ax.legend(loc="upper left")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
