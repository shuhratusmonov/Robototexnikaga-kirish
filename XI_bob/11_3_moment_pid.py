"""11.3-paragraf. Moment kirishli bir bo'g'imli robot (11.10):
J th'' + b th' + m g r cos th = tau; PD, PD + gravitatsiya kompensatsiyasi va PID."""
import numpy as np
from ctrl import J1, B1, MGR, sim_joint, step_metrics

TD = np.radians(30.0); thd = lambda t: (TD, 0.0)
wn = 20.0
Kp, Kd = J1 * wn**2, 2 * J1 * wn - B1                      # (11.12), zeta = 1
Kp3, Ki3, Kd3 = 3 * J1 * wn**2, J1 * wn**3, 3 * J1 * wn - B1  # (s + wn)^3
ctr = {"PD": lambda t, th, w, ei: Kp * (TD - th) - Kd * w,
       "PD+g": lambda t, th, w, ei: Kp * (TD - th) - Kd * w + MGR * np.cos(th),
       "PID": lambda t, th, w, ei: Kp3 * (TD - th) + Ki3 * ei - Kd3 * w}
res = {}
for name, c in ctr.items():
    o = sim_joint(c, thd, T=2.0)
    Mp, ts = step_metrics(o[:, 0], o[:, 2], TD)
    res[name] = (np.degrees(o[-1, 2]), Mp, ts)
    print(f"{name:5s} e(2 s)={res[name][0]:7.4f} grad  Mp={Mp:5.1f}%  ts={ts:.3f} s")
print(f"Kp={Kp:.0f}, Kd={Kd:.1f}; PID: Kp={Kp3:.0f}, Ki={Ki3:.0f}, Kd={Kd3:.1f}")

ess = np.degrees(MGR * np.cos(TD) / Kp)                  # (11.13) chiziqli baho
print(f"PD barqaror xato bahosi: {ess:.3f} grad")
assert abs(res["PD"][0] - 0.499) < 0.002 and abs(res["PD"][0] - ess) < 0.01
assert abs(res["PD+g"][0]) < 1e-4 and abs(res["PID"][0]) < 1e-3
assert abs(res["PID"][1] - 24.6) < 0.2
print("barcha sinovlar o'tdi")

def chizma():
    """PD, PD+g va PID boshqaruvida bo'g'im burchagi."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for name, c in ctr.items(): o = sim_joint(c, thd, T=2.0); ax.plot(o[:, 0], 30 - np.degrees(o[:, 2]), label=name)
    ax.axhline(30, color="black", ls="--", lw=1, label="topshiriq"); ax.set_xlim(0, 1); ax.set_xlabel("vaqt, s"); ax.set_ylabel("theta, grad"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
