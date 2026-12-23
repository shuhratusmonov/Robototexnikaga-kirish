"""9.2-paragraf. Kubik va beshinchi darajali vaqt masshtablari (9.8)-(9.12)."""
import numpy as np
from traj import cubic, quintic, t_min_poly, trap_time

if __name__ == '__main__':
    t = np.linspace(0, 1, 100001)
    c, q = np.array([cubic(1, x) for x in t]), np.array([quintic(1, x) for x in t])
    print('kubik: max s\' =', c[:, 1].max().round(4), ' max |s\'\'| =', abs(c[:, 2]).max().round(4))
    print('kvintik: max s\' =', q[:, 1].max().round(4), ' max |s\'\'| =', abs(q[:, 2]).max().round(4), ' max |s\'\'\'| =', abs(q[:, 3]).max())
    assert np.isclose(c[:, 1].max(), 1.5) and np.isclose(abs(c[:, 2]).max(), 6)                     # (9.9)
    assert np.isclose(q[:, 1].max(), 1.875) and np.isclose(abs(q[:, 2]).max(), 10 / np.sqrt(3), atol=1e-6)  # (9.11)
    assert np.isclose(abs(q[:, 3]).max(), 60)
    d, vmax, amax = np.pi / 2, 2.0, 5.0
    Tc, Tq, Tt = t_min_poly(d, vmax, amax, 'cubic'), t_min_poly(d, vmax, amax), trap_time(d, vmax, amax)
    print(f'T_min: kubik {Tc:.3f} s, kvintik {Tq:.3f} s, trapetsiya {Tt:.3f} s')
    assert np.isclose(Tc, 1.373, atol=1e-3) and np.isclose(Tq, 1.473, atol=1e-3) and np.isclose(Tt, 1.185, atol=1e-3)
    s, sd, sdd, sddd = quintic(Tq, 0.0)
    print(f'kvintik, t = 0 dagi jerk: {d*sddd:.1f} rad/s^3')
    assert np.isclose(d * sddd, 60 * d / Tq**3)
    print("barcha sinovlar o'tdi")

def chizma():
    """Kubik va beshinchi darajali vaqt masshtablari (T = 1 s)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, nom in enumerate(("s", "s', 1/s", "s'', 1/s²")):
        ax[i].plot(t[::200], c[::200, i], label="kubik"); ax[i].plot(t[::200], q[::200, i], label="kvintik")
        ax[i].set_xlabel("vaqt, s"); ax[i].set_ylabel(nom); ax[i].legend()
    fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
