"""12.5-paragraf. Kuch--harakat dualligi va statika: stol ustidagi quti (5 kg, asosi 0,2 m)
gorizontal itarilganda muvozanat chegarasi va harakat turi (sirpanish yoki ag'darilish)
(12.15)-(12.14). Og'irlik markazi koordinata boshida, asos y = -0,15 m da."""
import numpy as np
from grasp import max_push, tip_or_slide, G

m, w, mu, yb = 5.0, 0.2, 0.4, -0.15
C = [((-w / 2, yb), (0, 1)), ((w / 2, yb), (0, 1))]          # asos burchaklaridagi kontaktlar
res = {}
for h in (0.10, 0.20, 0.25, 0.30, 0.40):                     # itarish balandligi asosdan, m
    F_lp = max_push(C, mu, m, np.array([-w / 2, yb + h]), (1, 0))   # (12.14) LP bo'yicha
    mode, Fs, Ft = tip_or_slide(h, mu, m, w)                       # (12.15)
    res[h] = (F_lp, min(Fs, Ft), mode)
    print(f"h = {h:.2f} m: F_max (LP) = {F_lp:6.2f} N, formula = {min(Fs, Ft):6.2f} N -> {mode}")
h_cr = w / (2 * mu)
print(f"chegaraviy balandlik h* = w/(2 mu) = {h_cr:.2f} m")
for h, (a, b, md) in res.items(): assert abs(a - b) < 1e-3 * b + 1e-6
assert res[0.10][2] == "sirpanish" and res[0.40][2] == "ag'darilish" and abs(h_cr - 0.25) < 1e-12
print("barcha sinovlar o'tdi")

def chizma():
    """Itarish balandligi: sirpanish va ag'darilish chegaralari."""
    import matplotlib.pyplot as plt
    h = np.linspace(0.05, 0.45, 300); Fs = 0 * h + mu * m * G; Ft = m * G * w / (2 * h)
    fig, ax = plt.subplots(figsize=(7, 4.5)); ax.plot(h, Fs, "--", label="sirpanish chegarasi"); ax.plot(h, Ft, "--", label="ag'darilish chegarasi")
    ax.fill_between(h, 0, np.minimum(Fs, Ft), color="tab:green", alpha=0.2, label="muvozanat sohasi"); ax.plot(list(res), [r[0] for r in res.values()], "ko", label="chiziqli dasturlash natijasi")
    ax.axvline(h_cr, color="gray", ls=":"); ax.set_ylim(0, 45); ax.set_xlabel("itarish balandligi h, m"); ax.set_ylabel("eng katta kuch, N"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
