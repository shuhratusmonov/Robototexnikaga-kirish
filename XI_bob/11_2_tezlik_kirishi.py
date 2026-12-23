"""11.2-paragraf. Tezlik kirishli bo'g'imni boshqarish (11.7)-(11.9):
P, oldindan uzatish + P (FF+P) va FF+PI qonunlari; yuritmada 0,05 rad/s ofset (drift)."""
import numpy as np
from traj import quintic
from ctrl import sim_velocity

A = np.radians(60.0)                                # 1 s da 0 -> 60 grad
thd = lambda t: (A * quintic(1.0, t)[0], A * quintic(1.0, t)[1])
Kp, Ki = 10.0, 25.0
laws = {"P": lambda e, ei, d: Kp * e,                       # (11.7)
        "FF+P": lambda e, ei, d: d + Kp * e,                # (11.8)
        "FF+PI": lambda e, ei, d: d + Kp * e + Ki * ei}     # (11.9)
res = {}
for name, law in laws.items():
    t, e = sim_velocity(law, thd, T=4.0, drift=0.05)
    res[name] = (np.degrees(np.abs(e).max()), np.degrees(e[-1]))
    print(f"{name:6s} max|e| = {res[name][0]:6.3f} grad, "
          f"e(4 s) = {res[name][1]:7.4f} grad")

ess = np.degrees(0.05 / Kp)                          # barqaror xato drift/Kp
print(f"nazariy barqaror xato (P va FF+P): {ess:.4f} grad")
assert abs(res["P"][0] - 10.222) < 0.01 and abs(res["FF+P"][0] - 0.301) < 0.005
assert abs(abs(res["FF+P"][1]) - ess) < 1e-3 and abs(res["FF+PI"][1]) < 1e-3
print("barcha sinovlar o'tdi")

def chizma():
    """Uch boshqaruv qonunidagi kuzatish xatosi."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, law in laws.items():
        t, e = sim_velocity(law, thd, T=4.0, drift=0.05); ax[0].plot(t, np.degrees(e), label=name)
        if name != "P": ax[1].plot(t, np.degrees(e), label=name, color="C1" if name == "FF+P" else "C2")
    ax[0].set_title("uchala qonun"); ax[1].set_title("yaqindan: FF+P va FF+PI")
    for a in ax: a.set_xlabel("vaqt, s"); a.set_ylabel("xato, grad"); a.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
