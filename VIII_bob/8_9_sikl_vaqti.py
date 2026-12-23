"""8.9-paragraf. Foydali yuk va eng qisqa harakat vaqti (8.59)-(8.61), virtual ishga tushirish (8.62)."""
import numpy as np
from dyn import rnea, model_2r, quintic, G0

QA, QB, TMAX = np.radians([-30, 60]), np.radians([60, -30]), np.array([180.0, 60.0])
G, N_MAX = 100, 6000                       # uzatish soni, dvigatel ayl/min (8.7-paragraf)

def peak(T, payload, N=301):
    Ml, Gl, Sl = model_2r(payload=payload); P = np.zeros(2)
    for q0, q1 in ((QA, QB), (QB, QA)):
        for t in np.linspace(0, T, N):
            s, sd, sdd = quintic(T, t); d = q1 - q0
            P = np.maximum(P, np.abs(rnea(q0 + s * d, sd * d, sdd * d, G0, np.zeros(6), Ml, Gl, Sl)))
    return P

def speed_ok(T):
    """Dvigatel tezligi: G*max|theta'| <= n_max (kvintik profil: 1,875*d/T)."""
    w = 1.875 * np.abs(QB - QA).max() / T
    return G * w * 60 / (2 * np.pi) <= N_MAX

def t_min(payload, lo=0.1, hi=3.0, it=30):
    """(8.60): ikkiga bo'lish usuli (moment va tezlik chegaralari)."""
    for _ in range(it):
        T = (lo + hi) / 2
        ok = np.all(peak(T, payload) <= TMAX) and speed_ok(T)
        lo, hi = (lo, T) if ok else (T, hi)
    return hi

def output(Tc, H=4000, oee=0.85):
    return 3600 / Tc * H * oee                                             # (8.61)

if __name__ == '__main__':
    print('yuk  T_min   T_c   dona/soat  mln/yil  tau2_max')
    R = {}
    for pl in (0, 2, 4, 6, 8):
        T = t_min(pl); Tc = 2 * T + 0.8; R[pl] = (T, Tc)
        print(f'{pl:3d} {T:6.3f} {Tc:6.3f} {3600/Tc:9.0f} {output(Tc)/1e6:8.2f} {peak(T, pl)[1]:8.1f}')
    assert np.isclose(R[4][0], 0.604, atol=1e-3) and np.isclose(R[6][0], 0.727, atol=1e-3)
    dQ = output(R[4][1]) - output(R[6][1]); foyda = dQ * 0.01
    print(f'2 kg yengillashtirish: +{dQ/1e3:.0f} ming dona/yil ({100*dQ/output(R[6][1]):.1f} %), +{foyda:.0f} $/yil, qoplanish {3500/foyda:.2f} yil')
    assert 0.5 < 3500 / foyda < 0.56
    S = (6 - 3.5) * 12000 - 9000                                            # (8.62)
    print('virtual ishga tushirish tejami:', S, '$'); assert S == 21000
    print("barcha sinovlar o'tdi")

def chizma():
    """Foydali yukning eng qisqa vaqt va unumdorlikka ta'siri."""
    import matplotlib.pyplot as plt
    yuk = np.array(list(R)); T = np.array([R[p][0] for p in R]); Q = np.array([output(R[p][1]) / 1e6 for p in R])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(yuk, T, "o-"); ax1.set_ylabel("eng qisqa harakat vaqti, s"); ax2.plot(yuk, Q, "o-", color="tab:green"); ax2.set_ylabel("yillik unumdorlik, mln dona")
    for ax in (ax1, ax2): ax.set_xlabel("foydali yuk, kg")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
