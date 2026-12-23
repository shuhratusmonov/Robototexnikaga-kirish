"""11.8-paragraf. Valni teshikka kiritish: faqat holat boshqaruvi (faska ushlash radiusi c)
va kuch nazoratli spiral izlash variantlarini yillik xarajat bo'yicha taqqoslash."""
import numpy as np

N = 500_000                    # yillik detal soni
rate = 60.0 / 3600             # katak soati narxi, $/s (60 $/soat)
sigma, c = 0.20, 0.60          # lateral xato (mm, har o'q bo'yicha), faska ushlash radiusi (mm)
P_A = 1 - np.exp(-c**2 / (2 * sigma**2))   # (11.31) Reley taqsimoti
P_B = 0.9995                   # kuch nazoratli kiritish muvaffaqiyati
loss = 30 * rate + 2.0         # bitta tiqilish: 30 s to'xtash + 2 $ brak
dt_B, I_B, life = 0.6, 10_000.0, 3   # qo'shimcha sikl (s), investitsiya ($), muddat (yil)

cost_A = N * (1 - P_A) * loss                 # (11.32)
op_B = N * (1 - P_B) * loss + N * dt_B * rate
cost_B = op_B + I_B / life
save = cost_A - op_B; payback = I_B / save * 12
print(f"P_A = {P_A:.4f}; tiqilishlar: A {N*(1-P_A):.0f}, B {N*(1-P_B):.0f} ta/yil")
print(f"yillik xarajat: A = {cost_A:.0f} $, B = {cost_B:.0f} $ (amortizatsiya bilan)")
print(f"yillik operatsion tejam {save:.0f} $, qoplanish {payback:.1f} oy")
# chegaraviy sigma: qaysi tarqoqlikdan boshlab kuch nazorati foydali
s = np.linspace(0.10, 0.30, 2001)
gain = N * np.exp(-c**2 / (2 * s**2)) * loss - op_B - I_B / life
s_be = s[np.argmax(gain > 0)]
print(f"chegaraviy sigma = {s_be:.3f} mm")
assert abs(P_A - 0.98889) < 1e-4 and abs(cost_A - 13886) < 2
assert abs(cost_B - 8958) < 2 and abs(payback - 14.5) < 0.1
assert abs(s_be - 0.191) < 0.002
print("barcha sinovlar o'tdi")

def chizma():
    """Joylashuv tarqoqligining yillik xarajatga ta'siri."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5)); ax.plot(s, (gain + cost_B) / 1000, label="A: faqat holat boshqaruvi")
    ax.axhline(cost_B / 1000, color="tab:green", label="B: kuch nazorati"); ax.plot(sigma, cost_A / 1000, "ro", label=f"sigma = {sigma} mm")
    ax.axvline(s_be, color="gray", ls="--"); ax.annotate(f"{s_be:.3f} mm", (s_be, 60), (-52, 0), textcoords="offset points")
    ax.set_xlabel("joylashuv xatosi sigma, mm"); ax.set_ylabel("xarajat, ming $/yil"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
