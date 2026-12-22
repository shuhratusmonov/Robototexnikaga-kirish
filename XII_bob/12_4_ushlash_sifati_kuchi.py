"""12.4-paragraf. Ushlash sifati va kerakli ushlash kuchi: epsilon ko'rsatkichi (12.11),
parallel ushlagich siqish kuchi (12.12) va vakuum so'rg'ichlar soni (12.13)."""
import numpy as np
from grasp import epsilon_quality, grip_force, vacuum_force

a = 0.05
Q = {}
for mu in (0.3, 0.5):
    for e in (0.0, 0.01, 0.02):
        C = [((a, e), (-1, 0)), ((-a, -e), (1, 0))]
        Q[(mu, e)] = epsilon_quality(C, mu, L=a)
        print(f"mu = {mu}, e = {e*1000:.0f} mm: epsilon = {Q[(mu, e)]:.4f}")
N = grip_force(m=2.0, a=5.0, mu=0.3, nf=2, S=2.0)        # (12.12)
print(f"siqish kuchi: N = {N:.1f} N")
F1 = vacuum_force(60, 40)                                  # (12.13), 60 kPa, d = 40 mm
need = 3.0 * (9.81 + 5.0) * 2.0                            # 3 kg, a = 5 m/s^2, S = 2
n_cups = int(np.ceil(need / F1))
print(f"bitta so'rg'ich: {F1:.1f} N, kerak {need:.1f} N -> {n_cups} ta so'rg'ich")
assert abs(Q[(0.3, 0.0)] - 0.1988) < 1e-3 and Q[(0.3, 0.02)] == 0.0
assert Q[(0.5, 0.0)] > Q[(0.5, 0.01)] > Q[(0.5, 0.02)] > 0
assert abs(N - 98.7) < 0.1 and abs(F1 - 75.4) < 0.1 and n_cups == 2
print("barcha sinovlar o'tdi")
