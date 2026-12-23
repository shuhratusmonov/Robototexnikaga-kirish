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

def chizma():
    """Zaryadlash quvvatining mavjudlik va park hajmiga ta'siri."""
    import matplotlib.pyplot as plt
    q = np.linspace(0.3, 6, 300); fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(q, A_charge(q), label="zaryadlash"); ax1.axhline(A_swap(5.0), color="tab:green", ls="--", label="batareya almashtirish 5 min"); ax1.plot([1, 3], [A_charge(1.0), A_charge(3.0)], "ko")
    ax1.set_ylabel("mavjudlik A"); ax1.legend(); ax2.plot(q, [fleet(A_charge(i)) for i in q], drawstyle="steps-mid"); ax2.set_ylabel("robotlar soni")
    for ax in (ax1, ax2): ax.set_xlabel("zaryadlash quvvati, kVt")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
