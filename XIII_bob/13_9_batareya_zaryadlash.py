"""13.9-paragraf. Batareya va zaryadlash strategiyasi: energiya bo'yicha mavjudlik (13.19),
uning park hajmiga ta'siri (13.17) va batareya resursi."""
import numpy as np

E_use, P = 2.0 * 0.8, 0.4                 # foydali energiya (kVt*soat, 80 % DoD), o'rtacha quvvat (kVt)
t_run = E_use / P                         # bir zaryadda ishlash, soat
def A_charge(Pc, eta=0.9):                # (13.19): zaryadlash bilan mavjudlik
    return 1 / (1 + P / (eta * Pc))
def A_swap(ts_min):                       # batareya almashtirish bilan
    return t_run / (t_run + ts_min / 60)
def fleet(A, WL=220.0, Tf=0.85):          # (13.17), 13.7-paragrafdagi ish yuki
    return int(np.ceil(WL / (60 * A * Tf) - 1e-9))
opts = {"oddiy zaryad 1 kVt": A_charge(1.0), "tez zaryad 3 kVt": A_charge(3.0),
        "batareya almashtirish 5 min": A_swap(5.0)}
res = {}
for k, A in opts.items():
    res[k] = (A, fleet(A))
    print(f"{k:28s}: A = {A:.3f}, kerakli robotlar {fleet(A)}")
h = 6000 * res["tez zaryad 3 kVt"][0]       # yillik ishlash soati (6000 soat ish vaqti)
cyc = P * h / E_use                       # ekvivalent to'liq sikllar
print(f"bir zaryadda {t_run:.1f} soat; yiliga {cyc:.0f} sikl, 3000 siklli LFP batareya {3000 / cyc:.1f} yil xizmat qiladi")
assert abs(t_run - 4.0) < 1e-12 and abs(res["oddiy zaryad 1 kVt"][0] - 0.6923) < 1e-4
assert [v[1] for v in res.values()] == [7, 5, 5] and abs(3000 / cyc - 2.30) < 0.01
print("barcha sinovlar o'tdi")
