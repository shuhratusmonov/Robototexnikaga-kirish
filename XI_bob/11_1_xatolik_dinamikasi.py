"""11.1-paragraf. Ikkinchi tartibli xatolik dinamikasi e'' + Kd e' + Kp e = 0 (11.2):
o'ta rostlanish va rostlanish vaqtini formulalar (11.4)-(11.5) va sonli yechim bo'yicha taqqoslash."""
import numpy as np
from ctrl import second_order, sim_error, step_metrics

wn = 20.0
rows = []
for zeta in (0.3, 0.7, 1.0, 2.0):
    Kp, Kd = wn**2, 2 * zeta * wn                  # (11.3)
    Mp_f, ts_f = second_order(wn, zeta)            # (11.4)-(11.5)
    t, e = sim_error(Kp, Kd)                       # (11.2)
    Mp_s, ts_s = step_metrics(t, e, 1.0)
    rows.append((zeta, Mp_f, ts_f, Mp_s, ts_s))
    print(f"zeta={zeta:.1f}  formula: Mp={Mp_f:5.1f}% ts={ts_f:.3f} s"
          f"  | sonli: Mp={Mp_s:5.1f}% ts={ts_s:.3f} s")

r = {z: (a, b, c, d) for z, a, b, c, d in rows}
assert abs(r[0.7][0] - 4.6) < 0.1 and abs(r[0.7][2] - 4.6) < 0.1
assert abs(r[0.7][3] - 0.299) < 0.005
assert abs(r[1.0][3] - 0.292) < 0.005          # ts = 5,83/wn (kritik so'nish)
assert abs(r[2.0][3] - 0.744) < 0.01           # sekin qutb -wn(zeta - sqrt(zeta^2-1))
print("barcha sinovlar o'tdi")
