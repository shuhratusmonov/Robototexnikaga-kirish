"""9.3-paragraf. Trapetsiyasimon va S-simon (jerk cheklangan) profillar (9.13)-(9.17)."""
import numpy as np
from traj import trapezoid, trap_time, scurve_time, scurve

if __name__ == '__main__':
    d, v, a, j = 1.2, 1.5, 3.0, 30.0
    Tt, Ts = trap_time(d, v, a), scurve_time(d, v, a, j)
    print(f'portal o\'qi: trapetsiya {Tt:.3f} s, S-profil {Ts:.3f} s (+{100*(Ts/Tt-1):.1f} %)')
    assert np.isclose(Tt, 1.3) and np.isclose(Ts, 1.4)
    print('j = 60 m/s^3:', round(scurve_time(d, v, a, 60), 3), 's')
    assert np.isclose(scurve_time(d, v, a, 60), 1.35)
    print('d = 0,5 m: trapetsiya', round(trap_time(0.5, v, a), 3), 's, S-profil', round(scurve_time(0.5, v, a, j), 3), 's')
    assert np.isclose(trap_time(0.5, v, a), 2 * np.sqrt(0.5 / 3)) and np.isclose(scurve_time(0.5, v, a, j), 0.9226, atol=1e-4)
    t, Q, V, A, J = scurve(d, v, a, j, n=200001)
    assert abs(Q[-1] - d) < 1e-3 and abs(V.max() - v) < 1e-3 and abs(A.max() - a) < 1e-3
    q, vv, aa = zip(*[trapezoid(d, v, a, x) for x in np.linspace(0, Tt, 2001)])
    assert np.isclose(q[-1], d) and np.isclose(max(vv), v)
    print("barcha sinovlar o'tdi")

def chizma():
    """Trapetsiyasimon va S-simon profillar."""
    import matplotlib.pyplot as plt
    x = np.linspace(0, Tt, 2001); fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, (tr, sp, nom) in enumerate(((q, Q, "yo'l, m"), (vv, V, "tezlik, m/s"), (aa, A, "tezlanish, m/s²"))):
        ax[i].plot(x, tr, label=f"trapetsiya, {Tt:.2f} s"); ax[i].plot(t[::100], sp[::100], label=f"S-profil, {Ts:.2f} s")
        ax[i].set_xlabel("vaqt, s"); ax[i].set_ylabel(nom); ax[i].legend(fontsize=8)
    fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
