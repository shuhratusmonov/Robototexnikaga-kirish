"""13.8-paragraf. Ichki logistikani avtomatlashtirish: avtoyuklagichlar va AMR parkining iqtisodiy
taqqoslanishi (qoplanish, NPV) hamda AMR himoya maydoni uzunligi (13.18)."""
import numpy as np

# avtoyuklagich varianti: 2 ta yuklagich x 3 smena
drivers, wage, fl_cost = 6, 20_000.0, 2 * 12_000.0
C_fork = drivers * wage + fl_cost                       # yillik xarajat, $
# AMR varianti: 5 ta robot (13.7-paragraf)
I = 5 * 40_000.0 + 80_000.0                             # robotlar + park dasturi va integratsiya
C_amr = 5 * 3_000.0 + 25_000.0 + 5 * 400.0             # xizmat + texnik xodim + energiya
S = C_fork - C_amr
pb = I / S
i, Y = 0.10, 7
npv = -I + sum(S / (1 + i)**t for t in range(1, Y + 1))
print(f"yuklagichlar: {C_fork:.0f} $/yil; AMR: I = {I:.0f} $, {C_amr:.0f} $/yil")
print(f"tejam {S:.0f} $/yil, qoplanish {pb:.2f} yil, NPV(10 %, 7 yil) = {npv:.0f} $")
def field(v, tr=0.1, a=0.8, C=0.1):                     # (13.18): himoya maydoni uzunligi
    return v * tr + v**2 / (2 * a) + C
for v in (0.5, 1.0, 1.5, 2.0):
    print(f"v = {v} m/s: himoya maydoni {field(v):.3f} m")
assert abs(S - 102_000) < 1e-6 and abs(pb - 2.745) < 1e-3 and abs(npv - 216_578) < 1
assert abs(field(1.5) - 1.656) < 1e-3
print("barcha sinovlar o'tdi")

def chizma():
    """Jamlangan diskontlangan pul oqimi va himoya maydoni uzunligi."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5)); t = np.arange(Y + 1); q = (-I + np.r_[0, np.cumsum(S / (1 + i) ** t[1:])]) / 1000
    ax1.bar(t, q, color=["tab:red" if k < 0 else "tab:green" for k in q]); ax1.axhline(0, color="black", lw=1); ax1.set_xlabel("yil"); ax1.set_ylabel("ming $"); ax1.set_title(f"NPV = {npv / 1000:.0f} ming $")
    x = np.linspace(0, 2, 100); ax2.plot(x, field(x)); ax2.plot([0.5, 1, 1.5, 2], [field(k) for k in (0.5, 1, 1.5, 2)], "ko"); ax2.set_xlabel("robot tezligi, m/s"); ax2.set_ylabel("himoya maydoni uzunligi, m")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
