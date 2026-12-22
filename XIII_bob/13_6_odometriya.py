"""13.6-paragraf. Odometriya (13.13)-(13.14): 4 m tomonli kvadrat bo'ylab harakatda g'ildirak
radiuslari va g'ildiraklar orasidagi masofa xatolarining (sistematik) hamda sirpanishning (tasodifiy) ta'siri."""
import numpy as np
from mobile import square_commands, run_odometry

r, d = 0.075, 0.25
cmds = square_commands(4.0, r, d)        # nominal model bo'yicha buyruqlar (16 m yo'l)
res = {}
for name, (rL, rR, dt) in {"nominal": (r, r, d), "radiuslar +-0,5 %": (1.005 * r, 0.995 * r, d),
                           "masofa 2d +2 %": (r, r, 1.02 * d), "ikkala radius +1 %": (1.01 * r, 1.01 * r, d)}.items():
    qt, qo = run_odometry(cmds, rL, rR, dt, r, d)
    res[name] = np.hypot(*(qt - qo)[1:])
    print(f"{name:20s}: haqiqiy oxirgi holat {np.round(qt[1:], 3)}, odometriya xatosi {res[name]:.3f} m")
rng = np.random.default_rng(1)
E = [np.hypot(*np.subtract(*run_odometry(cmds, r, r, d, r, d, 0.01, rng))[1:]) for _ in range(200)]
print(f"1 % tasodifiy sirpanish (200 sinov): o'rtacha {np.mean(E):.3f} m, 95-persentil {np.percentile(E, 95):.3f} m")
assert res["nominal"] < 1e-9 and abs(res["radiuslar +-0,5 %"] - 0.939) < 1e-3
assert abs(res["masofa 2d +2 %"] - 0.354) < 1e-3 and abs(res["ikkala radius +1 %"] - 0.178) < 1e-3
print("barcha sinovlar o'tdi")
