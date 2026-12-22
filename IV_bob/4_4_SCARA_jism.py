"""4.4. SCARA (RRPR): ishchi organ tizimidagi vint o'qlari va asbob almashtirish."""
import numpy as np
from kin import fk_space, fk_body, screw_rev, screw_pri, Ad, Tinv

a1, a2, h0, lt = 0.325, 0.275, 0.40, 0.10
M = np.array([[1, 0, 0, a1 + a2], [0, -1, 0, 0], [0, 0, -1, h0 - lt], [0, 0, 0, 1.0]])
S = [screw_rev([0, 0, 1], [0, 0, 0]), screw_rev([0, 0, 1], [a1, 0, 0]),
     screw_pri([0, 0, -1]), screw_rev([0, 0, -1], [a1 + a2, 0, 0])]
B = [Ad(Tinv(M)) @ s for s in S]                                  # (4.17)
print(np.round(np.array(B), 3))                                   # 4.5-jadval
th = [np.radians(30), np.radians(60), 0.08, np.radians(45)]
Tb, Ts = fk_body(M, B, th), fk_space(M, S, th)
print(np.round(Tb, 4))
assert np.allclose(Tb, Ts)
assert np.allclose(Tb[:3, 3], [0.2815, 0.4375, 0.22], atol=1e-4)
assert np.isclose(np.degrees(np.arctan2(Tb[1, 0], Tb[0, 0])), 45)
# Asbob almashtirish: yangi asbob 60 mm uzun -> faqat M va B o'zgaradi
Tt = np.eye(4); Tt[2, 3] = 0.06
M2 = M @ Tt; B2 = [Ad(Tinv(Tt)) @ b for b in B]
assert np.allclose(fk_body(M2, B2, th), Tb @ Tt)
assert np.allclose(fk_body(M2, B2, th)[:3, 3], [0.2815, 0.4375, 0.16], atol=1e-4)
print("barcha sinovlar o'tdi")
