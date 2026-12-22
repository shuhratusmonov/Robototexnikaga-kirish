"""13.6-paragraf (davomi). Mobil manipulyator: mekanum asos + 2R qo'l, Yakobian (13.15) va
vaznli psevdoteskari (13.16) bilan asos va qo'l harakatini taqsimlash."""
import numpy as np
from mobile import mm_fk, mm_jacobian, mm_rates

q = np.array([0, 0, 0, np.radians(30), np.radians(60)])   # (phi, x, y, th1, th2)
print("ishchi organ:", np.round(mm_fk(q), 4))
J = mm_jacobian(q)                                         # (13.15)
print("J_e =\n", np.round(J, 4))
v = np.array([0.1, 0.0])                                   # kerakli ishchi organ tezligi, m/s
R = {}
for name, W in (("teng vaznlar", np.eye(5)), ("asos 10 marta og'ir", np.diag([10, 10, 10, 1, 1]))):
    qd = mm_rates(q, v, W); R[name] = qd                   # (13.16)
    print(f"{name:20s}: asos {np.round(qd[:3], 4)}, qo'l {np.round(qd[3:], 4)}, J qd = {np.round(J @ qd, 6)}")
assert np.allclose(mm_fk(q), [0.2 + 0.4 * np.cos(np.pi / 6), 0.5]) and np.allclose(J @ R["teng vaznlar"], v)
assert np.linalg.norm(R["asos 10 marta og'ir"][:3]) < np.linalg.norm(R["teng vaznlar"][:3])
print("barcha sinovlar o'tdi")
