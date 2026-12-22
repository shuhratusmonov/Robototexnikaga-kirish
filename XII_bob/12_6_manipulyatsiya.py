"""12.6-paragraf. Ushlamasdan manipulyatsiya: 1) itaruvchi bilan kontakt yopishadimi (12.16);
2) tekis patnisda (ushlamasdan) tashishda sirpanish va ag'darilishsiz eng katta tezlanish (12.17)."""
import numpy as np
from grasp import push_sticks, G

mu_p = 0.25                                   # itaruvchi va jism orasidagi ishqalanish
n = np.array([1.0, 0.0])                      # kontakt normali (itarish tomoni)
res = {}
for ang in (0, 10, 14, 20, 30):               # itarish yo'nalishining normaldan og'ishi, gradus
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    res[ang] = push_sticks(d, n, mu_p)
    print(f"og'ish {ang:2d} gr: {'yopishadi' if res[ang] else 'sirpanadi'}")
print(f"konus yarim burchagi: {np.degrees(np.arctan(mu_p)):.2f} gr")
mu, w, hc = 0.5, 0.10, 0.15                   # patnis ishqalanishi, asos kengligi, og'irlik markazi balandligi
a_slide, a_tip = mu * G, G * w / (2 * hc)     # (12.17)
a_max = min(a_slide, a_tip)
print(f"a_sirp = {a_slide:.2f}, a_ag'd = {a_tip:.2f} m/s^2 -> a_max = {a_max:.2f} m/s^2")
d, S = 1.2, 1.5                               # ko'chirish masofasi (m), xavfsizlik koeffitsiyenti
T = 2 * np.sqrt(d / (a_max / S))             # bang-bang (tezlanish - sekinlanish) vaqti
print(f"{d} m ni tezlik cheklovisiz o'tish vaqti: {T:.2f} s")
assert [res[k] for k in (0, 10, 14, 20, 30)] == [True, True, True, False, False]
assert abs(a_tip - 3.27) < 0.01 and abs(T - 1.48) < 0.01
print("barcha sinovlar o'tdi")
