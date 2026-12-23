"""12.1-paragraf. Kontakt kinematikasi: stol ustidagi jismning (B -- qo'zg'almas stol) ikki chekka
nuqtasidagi kontakt holatlarini tezlik vinti bo'yicha aniqlash (12.1)-(12.3).
Holatlar: R -- dumalash/yopishish, S -- sirpanish, B -- ajralish, X -- kirib ketish."""
import numpy as np
from grasp import contact_mode

n = np.array([0.0, 1.0])                 # stol normali (yuqoriga)
P = [np.array([0.0, 0.0]), np.array([0.1, 0.0])]   # jism asosining chap va o'ng burchaklari, m
cases = {"tinch": (0, 0, 0), "o'ngga siljish": (0, 0.1, 0), "ko'tarish": (0, 0, 0.1),
         "chap burchak atrofida ag'darish": (1.0, 0, 0),
         "ag'darish + siljish": (1.0, 0.05, 0), "o'ng burchak atrofida ag'darish": (-1.0, 0, 0.1),
         "pastga bosish": (0, 0, -0.1)}
res = {}
for name, V in cases.items():
    res[name] = "".join(contact_mode(np.array(V, float), np.zeros(3), p, n) for p in P)
    print(f"{name:34s} V = {V}: {res[name]}")
assert res["tinch"] == "RR" and res["o'ngga siljish"] == "SS" and res["ko'tarish"] == "BB"
assert res["chap burchak atrofida ag'darish"] == "RB" and res["ag'darish + siljish"] == "SB"
assert res["o'ng burchak atrofida ag'darish"] == "BR" and res["pastga bosish"] == "XX"
print("barcha sinovlar o'tdi")
