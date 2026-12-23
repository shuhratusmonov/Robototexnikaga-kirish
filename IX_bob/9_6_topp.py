"""9.6-paragraf. Vaqt bo'yicha optimal parametrlash: erishuvchanlik tahliliga asoslangan algoritm (9.28)-(9.32)."""
import numpy as np, importlib
from traj import topp_ra, joint_line, path_coeffs, p2r, timing, quintic
from dyn import lagrange_2r

QA, QB = np.radians([-30, 60]), np.radians([60, -30])
TMAX, WMAX = np.array([180.0, 60.0]), 2 * np.pi * 6000 / 60 / 100

def quintic_tmin(payload, lo=0.1, hi=3.0):
    """VIII bob (8.60): beshinchi darajali profil uchun eng kichik T (moment va tezlik)."""
    p = p2r(payload); d = QB - QA
    def ok(T):
        if 1.875 * np.abs(d).max() / T > WMAX: return False
        for q0, q1 in ((QA, QB), (QB, QA)):
            for t in np.linspace(0, T, 301):
                s, sd, sdd, _ = quintic(T, t); dd = q1 - q0
                M, c, g = lagrange_2r(q0 + s * dd, sd * dd, p)
                if np.any(np.abs(M @ (sdd * dd) + c + g) > TMAX): return False
        return True
    for _ in range(30):
        T = (lo + hi) / 2; lo, hi = (lo, T) if ok(T) else (T, hi)
    return hi

def torques(s, x, u, payload, path):
    p = p2r(payload); out = []
    for k in range(len(u)):
        a, b, c = path_coeffs(*path(s[k]), p); out.append(a * u[k] + b * x[k] + c)
    return np.array(out)

if __name__ == '__main__':
    path = joint_line(QA, QB); res = {}
    for pl in (0, 3, 6):
        s, x, u, T = topp_ra(path, TMAX, wmax=WMAX, N=300, payload=pl)
        Tq = quintic_tmin(pl); res[pl] = (T, Tq)
        print(f'yuk {pl} kg: optimal T = {T:.3f} s, kvintik T = {Tq:.3f} s, yutuq {100*(1-T/Tq):.0f} %')
    assert np.isclose(res[3][0], 0.402, atol=2e-3) and np.isclose(res[3][1], 0.549, atol=2e-3)
    s, x, u, T = topp_ra(path, TMAX, wmax=WMAX, N=300, payload=3)
    tau = torques(s, x, u, 3, path)
    sat = np.max(np.abs(tau) / TMAX, axis=1)
    print(f'moment chegarasida yoki tezlik chegarasida: {np.mean((sat > 0.995) | (np.sqrt(x[:-1]) > 3.99)):.0%} qadamlar')
    assert np.all(np.abs(tau) <= TMAX + 1e-6) and np.sqrt(x.max()) <= 4.0 + 1e-6
    s2, x2, u2, T2 = topp_ra(path, TMAX, wmax=None, N=300, payload=3)
    print(f'tezlik chegarasisiz: T = {T2:.3f} s, eng katta s\' = {np.sqrt(x2.max()):.2f} 1/s')
    t = timing(s, x); assert np.isclose(t[-1], T)
    print("barcha sinovlar o'tdi")

def chizma():
    """Vaqt bo'yicha optimal harakat: tezlik profili va bo'g'im momentlari."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(s, np.sqrt(x), label=f"optimal, T = {T:.3f} s"); ax1.plot(s2, np.sqrt(x2), "--", label=f"tezlik chegarasisiz, T = {T2:.3f} s")
    ax1.set_xlabel("yo'l parametri s"); ax1.set_ylabel("s', 1/s"); ax1.legend(loc="lower center")
    for i in range(2): ax2.plot(t[:-1], 100 * tau[:, i] / TMAX[i], label=f"{i + 1}-bo'g'im")
    for y in (-100, 100): ax2.axhline(y, color="tab:red", ls="--", lw=1)
    ax2.set_xlabel("vaqt, s"); ax2.set_ylabel("moment, chegaraga nisbatan %"); ax2.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
