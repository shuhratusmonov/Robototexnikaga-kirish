"""Robototexnikaga kirish darsligi, 1.2-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import math

def cagr(n0, nk, k):
    """O'rtacha yillik o'sish sur'ati (1.5)."""
    return (nk / n0) ** (1 / k) - 1

def robot_density(n_robots, n_workers):
    """Robot zichligi (1.4): 10 000 xodimga to'g'ri keladigan robotlar."""
    return n_robots / n_workers * 10_000

r = cagr(248, 587, 10)
rho = robot_density(60, 1250)
need = math.ceil(1066 * 1250 / 10_000)
print(f"r = {100*r:.1f} %, rho = {rho:.0f}, "
      f"kerak = {need}, qo'shimcha = {need - 60}")

assert math.isclose(248 * (1 + r) ** 10, 587)   # teskari tekshiruv
assert robot_density(need, 1250) >= 1066 > robot_density(need - 1, 1250)
print("barcha sinovlar o'tdi")
