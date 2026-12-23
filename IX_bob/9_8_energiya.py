"""9.8-paragraf. Harakat vaqti va energiya sarfi (9.36)-(9.38): «shoshilmaslik» samarasi."""
import numpy as np
from traj import quintic, p2r
from dyn import lagrange_2r

QA, QB = np.radians([-30, 60]), np.radians([60, -30])
KT, R, JM, G = 0.8, 1.5, 1.2e-4, 100            # N*m/A, Om, kg*m^2, uzatish soni

def cycle_energy(T, Tc=4.0, payload=3.0, dt=1e-3):
    """Bir sikl (borish, kutish, qaytish, kutish) uchun energiya, J: mis isroflari + musbat mexanik quvvat (9.36)-(9.37)."""
    p = p2r(payload); E = Ecu = 0.0; dwell = Tc / 2 - T
    for q0, q1 in ((QA, QB), (QB, QA)):
        d = q1 - q0; rows = []
        for t in np.arange(0, T, dt):
            s, sd, sdd, _ = quintic(T, t); M, c, g = lagrange_2r(q0 + s * d, sd * d, p)
            rows.append((M @ (sdd * d) + c + g, sd * d, sdd * d))
        rows += [(lagrange_2r(q1, np.zeros(2), p)[2], np.zeros(2), np.zeros(2))] * int(round(dwell / dt))
        for tau, w, a in rows:
            tm = tau / G + JM * G * a; pcu = R * np.sum((tm / KT)**2); pm = np.sum(tm * w * G)
            E += (pcu + max(pm, 0.0)) * dt; Ecu += pcu * dt
    return E, Ecu

if __name__ == '__main__':
    res = {}
    for T in (0.55, 0.6, 0.8, 1.0, 1.2, 1.6):
        E, Ecu = cycle_energy(T); res[T] = E
        print(f'T = {T:.2f} s: {E:6.1f} J/sikl (mis isroflari {Ecu:.1f} J)')
    assert np.isclose(res[0.55], 172.7, atol=0.2) and np.isclose(res[1.2], 85.1, atol=0.2)
    n = 4000 * 3600 / 4.0; dE = (res[0.55] - res[1.2]) * n / 3.6e6         # kVt*soat/yil (9.38)
    print(f'sekinlashtirish tejami: {dE:.1f} kVt*soat/yil = {0.10*dE:.1f} $/yil')
    assert np.isclose(dE, 87.7, atol=0.3)
    idle = 1500 * (0.150 - 0.040)                                            # eko-rejim, kVt*soat/yil
    print(f'tanaffuslarda eko-rejim: {idle:.0f} kVt*soat/yil = {0.10*idle:.1f} $/yil')
    assert idle > dE
    print("barcha sinovlar o'tdi")

def chizma():
    """Harakat vaqtining energiya sarfiga ta'siri."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5)); ax.plot(list(res), list(res.values()), "o-")
    for x, y in res.items(): ax.annotate(f"{y:.0f}", (x, y), (5, 6), textcoords="offset points")
    ax.set_xlabel("harakat vaqti T, s (sikl 4 s)"); ax.set_ylabel("energiya, J/sikl")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
