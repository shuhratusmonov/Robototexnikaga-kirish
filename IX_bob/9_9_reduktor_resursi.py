"""9.9-paragraf. Harakat profili, reduktor resursi va qoldiq tebranish (9.39)-(9.41)."""
import numpy as np
from traj import cubic, quintic, trapezoid, p2r
from dyn import lagrange_2r

QA, QB = np.radians([-30, 60]), np.radians([60, -30])
T0, N0, K = 167.0, 15.0, 6000.0                     # reduktor: nominal moment N*m, ayl/min, soat

def prof(name, T, t):
    if name == 'kubik': return cubic(T, t)
    if name == 'kvintik': return quintic(T, t)[:3]
    v = 1.5 / T; return trapezoid(1.0, v, v / (T / 3), t)          # t_a = T/3

def joint1_cycle(name, T=0.6, dwell=0.4, payload=3.0, dt=1e-3):
    p = p2r(payload); tau, w = [], []
    for q0, q1 in ((QA, QB), (QB, QA)):
        d = q1 - q0
        for t in np.arange(0, T, dt):
            s, sd, sdd = prof(name, T, t); M, c, g = lagrange_2r(q0 + s * d, sd * d, p)
            tau.append((M @ (sdd * d) + c + g)[0]); w.append(sd * d[0])
        n = int(round(dwell / dt)); tau += [lagrange_2r(q1, np.zeros(2), p)[2][0]] * n; w += [0.0] * n
    return np.abs(tau), np.abs(w) * 60 / (2 * np.pi)

def life(Tq, n):
    """(9.39)-(9.40): ekvivalent moment, o'rtacha tezlik va L10 resurs, soat."""
    Tm = (np.sum(n * Tq**(10 / 3)) / np.sum(n))**0.3; Nm = n.mean()
    return K * (N0 / Nm) * (T0 / Tm)**(10 / 3), Tm, Nm

def residual(name, T=0.6, k=2e4, J=2.89, zeta=0.05, dt=1e-4):
    """Elastik bo'g'im (8.49): harakatdan keyingi qoldiq tebranish amplitudasi, rad."""
    d = np.radians(90); c = 2 * zeta * np.sqrt(k * J); x = v = 0.0; r = 0.0
    for t in np.arange(0, T + 0.3, dt):
        s, sd, _ = prof(name, T, t); a = (k * (s * d - x) + c * (sd * d - v)) / J; v += a * dt; x += v * dt
        if t > T: r = max(r, abs(x - s * d))
    return r

if __name__ == '__main__':
    out = {}
    for name in ('trapetsiya', 'kubik', 'kvintik'):
        L, Tm, Nm = life(*joint1_cycle(name)); r = residual(name); out[name] = (L, r)
        print(f'{name:10s}: T_m = {Tm:5.1f} N*m, N_m = {Nm:5.2f} ayl/min, L10 = {L:6.0f} soat, qoldiq tebranish uchida {0.9e3*r:.2f} mm')
    assert out['kubik'][0] > out['trapetsiya'][0] > out['kvintik'][0]
    assert out['kvintik'][1] < 0.2 * min(out['kubik'][1], out['trapetsiya'][1])
    assert np.isclose(out['kvintik'][0], 20361, rtol=0.01)
    print("barcha sinovlar o'tdi")

def chizma():
    """Uch profil: tezlik, reduktor resursi va qoldiq tebranish."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4)); t = np.linspace(0, 0.6, 301); nom = list(out)
    for n in nom: ax[0].plot(t, [prof(n, 0.6, i)[1] for i in t], label=n)
    ax[0].set_xlabel("vaqt, s"); ax[0].set_ylabel("s', 1/s"); ax[0].legend(fontsize=8)
    ax[1].bar_label(ax[1].bar(nom, [out[n][0] / 1000 for n in nom], color=["C0", "C1", "C2"]), fmt="%.1f"); ax[1].set_ylabel("resurs, ming soat")
    ax[2].bar_label(ax[2].bar(nom, [900 * out[n][1] for n in nom], color=["C0", "C1", "C2"]), fmt="%.2f"); ax[2].set_ylabel("qoldiq tebranish, mm"); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
