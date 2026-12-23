"""13.2-paragraf. Differensial yuritmali robot (13.5), Pfaff cheklovi (13.4) va avtomobil modeli
(13.6)-(13.7): aylana bo'ylab harakat va eng kichik burilish radiusi."""
import numpy as np
from mobile import diff_drive, car, integrate, pfaffian

r, d = 0.075, 0.25                       # g'ildirak radiusi, markazdan g'ildirakkacha (m)
uL, uR = 8.0, 12.0                       # g'ildirak tezliklari (rad/s)
qd = diff_drive([0, 0, 0], uL, uR, r, d)
R = d * (uR + uL) / (uR - uL)            # aylanish radiusi
q5 = integrate(lambda q: diff_drive(q, uL, uR, r, d), [0, 0, 0], 5.0)
print(f"v = {qd[1]:.3f} m/s, omega = {qd[0]:.3f} rad/s, R = {R:.3f} m")
print("5 s dan keyin q =", np.round(q5, 3))
print("Pfaff cheklovi:", round(pfaffian(q5, diff_drive(q5, uL, uR, r, d)), 12))
L, dmax = 2.7, np.radians(35)            # avtomobil bazasi, eng katta rul burchagi
Rmin = L / np.tan(dmax)                  # (13.7)
w = car([0, 0, 0], 1.0, dmax, L)[0]
print(f"avtomobil: R_min = {Rmin:.2f} m, 1 m/s da omega = {w:.3f} rad/s")
assert abs(R - 1.25) < 1e-12 and np.allclose(q5, [3.0, 1.25 * np.sin(3), 1.25 * (1 - np.cos(3))], atol=1e-9)
assert abs(Rmin - 3.856) < 1e-3
print("barcha sinovlar o'tdi")

def chizma():
    """Turli g'ildirak tezliklarida differensial robotning yo'li."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5.5)); t = np.linspace(0, 5, 26)
    for a, b in ((uL, uR), (9.0, 11.0), (10.0, 10.0)):
        q = np.array([[0, 0, 0]] + [integrate(lambda q: diff_drive(q, a, b, r, d), [0, 0, 0], i) for i in t[1:]])
        ax.plot(q[:, 1], q[:, 2], label=f"uL = {a:.0f}, uR = {b:.0f} rad/s"); ax.quiver(q[::5, 1], q[::5, 2], np.cos(q[::5, 0]), np.sin(q[::5, 0]), color="gray", scale=22, width=0.005)
    ax.plot(0, 0, "go"); ax.set_aspect("equal"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_ylim(-0.2, 3.6); ax.set_title("5 s davomidagi harakat"); ax.legend(loc="upper left")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
