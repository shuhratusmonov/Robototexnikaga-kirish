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
