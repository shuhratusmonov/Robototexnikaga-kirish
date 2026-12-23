"""8.4-paragraf. To'g'ri dinamika va simulyatsiya (8.29)-(8.35): erkin tushish, Eyler va RK4."""
import numpy as np
from dyn import fwd_dyn, rk4_step, mass_matrix, grav, lagrange_2r, model_2r, P2R, G0

Ml, Gl, Sl = model_2r(); F0 = np.zeros(6)
f = lambda x, u: np.r_[x[2:], fwd_dyn(x[:2], x[2:], u, G0, F0, Ml, Gl, Sl)]      # (8.32)

def energy(x, p=P2R):
    """(8.35): E = K + P."""
    M = lagrange_2r(x[:2], x[2:])[0]
    P = p['g'] * ((p['m1'] * p['r1'] + p['m2'] * p['L1']) * np.sin(x[0]) + p['m2'] * p['r2'] * np.sin(x[0] + x[1]))
    return 0.5 * x[2:] @ M @ x[2:] + P

def simulate(method, dt, Tend=1.0, tau=lambda x: np.zeros(2)):
    x = np.zeros(4); E0 = energy(x); X = [x]
    for _ in range(int(round(Tend / dt))):
        u = tau(x)
        x = x + dt * f(x, u) if method == 'eyler' else rk4_step(f, x, u, dt)            # (8.33), (8.34)
        X.append(x)
    return np.array(X), energy(x) - E0

if __name__ == '__main__':
    M = mass_matrix(np.zeros(2), Ml, Gl, Sl)                                         # (8.30)
    assert np.allclose(M, lagrange_2r([0, 0], [0, 0])[0])
    a0 = f(np.zeros(4), np.zeros(2))[2:]; print('boshlang\'ich tezlanish:', a0.round(2))
    assert np.allclose(a0, [-26.299, 38.823], atol=1e-3)
    print('usul    dt      theta1   theta2   dE, J')
    res = {}
    for meth in ('eyler', 'rk4'):
        for dt in (0.01, 0.001):
            X, dE = simulate(meth, dt); res[meth, dt] = (np.degrees(X[-1, :2]), dE)
            print(f'{meth:6s} {dt:6.3f} {res[meth, dt][0][0]:8.2f} {res[meth, dt][0][1]:8.2f}  {dE:.2e}')
    assert abs(res['rk4', 0.01][1]) < 1e-4 and abs(res['eyler', 0.01][1]) > 1
    assert np.allclose(res['rk4', 0.01][0], res['rk4', 0.001][0], atol=0.01)
    assert np.allclose(res['rk4', 0.001][0], [-166.104, -24.237], atol=0.01)
    X, _ = simulate('rk4', 0.01, tau=lambda x: grav(x[:2], G0, Ml, Gl, Sl))           # tau = g(theta)
    assert np.abs(X[:, :2]).max() < 1e-9; print('gravitatsiya kompensatsiyasi: robot joyida qoldi')
    print("barcha sinovlar o'tdi")

def chizma():
    """Erkin tushish: Eyler va RK4 usullari bir xil qadamda."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for usul, dt, c, uslub in (("rk4", 0.001, "black", "-"), ("rk4", 0.01, "tab:green", "--"), ("eyler", 0.01, "tab:red", "-")):
        Y, _ = simulate(usul, dt); t = dt * np.arange(len(Y))
        for i in range(2): ax[i].plot(t, np.degrees(Y[:, i]), color=c, ls=uslub, label=f"{'RK4' if usul == 'rk4' else 'Eyler'}, dt = {dt} s")
    for i in range(2): ax[i].set_xlabel("vaqt, s"); ax[i].set_ylabel(f"theta{i + 1}, grad"); ax[i].legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
