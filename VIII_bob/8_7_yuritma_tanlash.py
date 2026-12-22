"""8.7-paragraf. Dinamik model asosida servodvigatel tanlash (8.51)-(8.54)."""
import numpy as np
from dyn import rnea, grav, mass_matrix, model_2r, quintic, G0

QA, QB = np.radians([-30, 60]), np.radians([60, -30])
KATALOG = {'A': (1.27, 4.46, 6000, 0.37e-4, 480), 'B': (2.39, 8.36, 6000, 1.20e-4, 620), 'C': (3.18, 9.55, 6000, 2.00e-4, 850)}

def cycle(payload=3.0, T=0.6, dwell=0.4, dt=1e-3):
    """Sikl: QA->QB, to'xtash, QB->QA, to'xtash. 1-bo'g'im uchun (t, tau, v, a)."""
    Ml, Gl, Sl = model_2r(payload=payload); rows = []; t0 = 0.0
    for q0, q1 in ((QA, QB), (QB, QA)):
        for t in np.arange(0, T, dt):
            s, sd, sdd = quintic(T, t); d = q1 - q0
            rows.append((t0 + t, rnea(q0 + s * d, sd * d, sdd * d, G0, np.zeros(6), Ml, Gl, Sl)[0], sd * d[0], sdd * d[0]))
        t0 += T; g1 = grav(q1, G0, Ml, Gl, Sl)[0]
        rows += [(t0 + t, g1, 0.0, 0.0) for t in np.arange(0, dwell, dt)]; t0 += dwell
    return np.array(rows)

def motor_torque(P, Jm, G=100, eta=0.85, tc=4.0, b=2.0):
    """(8.52): dvigatel momenti (ishqalanish va rotor inertsiyasi bilan)."""
    _, tau, v, a = P.T
    return (tau + tc * np.sign(v) + b * v) / (eta * G) + Jm * G * a

if __name__ == '__main__':
    P = cycle(); tau, v = P[:, 1], P[:, 2]
    rms = np.sqrt(np.mean(tau ** 2))                                                    # (8.51)
    print(f'1-bo\'g\'im: eng katta {abs(tau).max():.1f} N*m, RMS {rms:.1f} N*m, tezlik {abs(v).max():.2f} rad/s')
    assert np.isclose(abs(tau).max(), 162.9, atol=0.1) and np.isclose(rms, 86.3, atol=0.1)
    Ml, Gl, Sl = model_2r(payload=3.0)
    JL = [mass_matrix(q, Ml, Gl, Sl)[0, 0] for q in np.linspace(QA, QB, 50)]
    nmax = abs(v).max() * 100 * 60 / (2 * np.pi)
    res = {}
    for k, (tn, tp, nm, Jm, narx) in KATALOG.items():
        tm = motor_torque(P, Jm); pk, r = abs(tm).max(), np.sqrt(np.mean(tm ** 2))
        kJ = (min(JL) / (1e4 * Jm), max(JL) / (1e4 * Jm))                              # (8.53)
        ok = pk <= 0.8 * tp and r <= 0.8 * tn and nmax <= nm and kJ[1] <= 10
        res[k] = (pk, r, kJ, ok)
        print(f'{k}: eng katta {pk:.2f}/{tp} ({100*pk/tp:.0f} %), RMS {r:.2f}/{tn} ({100*r/tn:.0f} %), k_J {kJ[0]:.1f}-{kJ[1]:.1f}, n {nmax:.0f} ayl/min -> {"mos" if ok else "mos emas"}')
    assert not res['A'][3] and res['B'][3] and res['C'][3]
    Gopt = np.sqrt(min(JL) / 1.2e-4); Gv = 6000 * 2 * np.pi / (60 * abs(v).max())        # (8.54)
    print(f'G* = {Gopt:.0f}, tezlik bo\'yicha G <= {Gv:.0f}'); assert np.isclose(Gopt, 194, atol=1) and np.isclose(Gv, 128, atol=1)
    print("barcha sinovlar o'tdi")
