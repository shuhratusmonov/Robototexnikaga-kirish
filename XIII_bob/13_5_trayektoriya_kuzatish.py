"""13.5-paragraf. Teskari aloqali boshqaruv: differensial robotning aylana trayektoriyani Kanayama
qonuni (13.11)-(13.12) bilan kuzatishi, koeffitsiyentlar ta'siri."""
import numpy as np
from mobile import track, circle_ref

ref = circle_ref(R=1.0, v=0.5)
q0 = [np.pi / 2 + 0.3, 1.3, -0.2]        # boshlang'ich xato: 0,36 m va 17 gr
out = {}
for k in ((0.5, 1.0, 1.0), (1.0, 4.0, 2.0), (2.0, 10.0, 4.0)):
    lg = track(q0, ref, 20.0, *k)
    e = np.hypot(lg[:, 4], lg[:, 5]); t1 = lg[np.argmax(e < 0.01), 0]
    out[k] = (t1, e[10000], lg[:, 7].max(), abs(lg[:, 8]).max())
    print(f"k = {k}: e(0) = {e[0]:.3f} m, e < 1 sm vaqti {t1:5.2f} s, e(10 s) = {e[10000]*1000:6.2f} mm,"
          f" v_max = {out[k][2]:.2f} m/s, |w|_max = {out[k][3]:.2f} rad/s")
assert abs(out[(1.0, 4.0, 2.0)][0] - 4.19) < 0.02 and out[(2.0, 10.0, 4.0)][2] > 1.0
assert out[(0.5, 1.0, 1.0)][0] > 14
print("barcha sinovlar o'tdi")
