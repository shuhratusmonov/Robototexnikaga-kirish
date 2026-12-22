"""11.5-paragraf. Vazifalar fazosida boshqarish: ishchi organ r = 0,1 m aylana bo'ylab 1 s da
bir marta aylanadi. (11.21) -- vazifalar fazosidagi hisoblangan momentlar, (11.22) -- J^T PD + g."""
import numpy as np
from ctrl import sim_task

res = {}
for mode, name in (("ct", "vazifalar fazosidagi HM"), ("jt", "J^T PD + g")):
    t, E = sim_task(mode, T=2.0)
    res[mode] = (E.max() * 1000, E[t > 1.0].max() * 1000, E[t > 1.0].mean() * 1000)
    print(f"{name:24s} max|e| = {res[mode][0]:6.2f} mm, "
          f"2-aylanishda max = {res[mode][1]:6.2f} mm, o'rtacha = {res[mode][2]:6.2f} mm")

assert abs(res["ct"][0] - 11.14) < 0.05 and res["ct"][1] < 0.3
assert res["jt"][1] > 30.0
print("barcha sinovlar o'tdi")
