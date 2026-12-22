"""12.3-paragraf. Ishqalanishli ikki barmoqli ushlash: kontaktlar kvadratning qarama-qarshi
tomonlarida, siljish e (m) va ishqalanish koeffitsiyenti mu ga qarab kuch bo'yicha qamrash
(12.8)-(12.10) va Nguyen sharti."""
import numpy as np
from grasp import force_closure, antipodal_ok

a = 0.05
rows = []
for mu in (0.1, 0.3, 0.5):
    for e in (0.0, 0.01, 0.02):
        C = [((a, e), (-1, 0)), ((-a, -e), (1, 0))]
        fc = force_closure(C, mu)[0]; ap = antipodal_ok(C[0][0], C[0][1], C[1][0], C[1][1], mu)
        ang = np.degrees(np.arctan(2 * e / (2 * a)))
        rows.append((mu, e, fc)); assert fc == ap
        print(f"mu = {mu:.1f} (konus {np.degrees(np.arctan(mu)):4.1f} gr), e = {e*1000:2.0f} mm,"
              f" chiziq burchagi {ang:4.1f} gr: qamrash {fc}")
assert [r[2] for r in rows] == [True, False, False, True, True, False, True, True, True]
print("barcha sinovlar o'tdi")
