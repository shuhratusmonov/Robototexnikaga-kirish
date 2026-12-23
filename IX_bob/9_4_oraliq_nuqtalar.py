"""9.4-paragraf. Oraliq nuqtalardan o'tuvchi kubik trayektoriyalar (9.18)-(9.21)."""
import numpy as np
from traj import via_heuristic, via_cubic, spline_vel

q, t = np.array([0, 40, 70, 30.0]), np.array([0, 1, 2, 3.0])

if __name__ == '__main__':
    vh, vs = via_heuristic(q, t), spline_vel(q, t)
    print('evristik tezliklar:', vh, ' splayn tezliklari:', vs.round(2))
    assert np.allclose(vh, [0, 35, 0, 0]) and np.allclose(vs, [0, 58, -22, 0])
    T = np.linspace(0, 3, 30001)
    for name, v in (('evristik', vh), ('splayn', vs)):
        P, V, A = via_cubic(q, t, v, T)
        print(f'{name}: max|v| = {abs(V).max():.1f} grad/s, max|a| = {abs(A).max():.1f} grad/s^2, max q = {P.max():.2f} grad')
        assert np.allclose(via_cubic(q, t, v, t)[0], q)
    Ph, Vh, Ah = via_cubic(q, t, vh, T); Ps, Vs, As = via_cubic(q, t, vs, T)
    assert np.isclose(abs(Ah).max(), 240) and np.isclose(abs(As).max(), 196, atol=0.1) and np.isclose(Ps.max(), 71.674, atol=1e-3)
    jump_h = np.max(np.abs(np.diff(Ah)))            # tezlanish sakrashlari
    print(f'evristikada tezlanish sakrashi {jump_h:.0f} grad/s^2, splaynda {np.max(np.abs(np.diff(As))):.2f}')
    assert jump_h > 100 and np.max(np.abs(np.diff(As))) < 1
    print("barcha sinovlar o'tdi")

def chizma():
    """Oraliq nuqtalardan o'tuvchi ikki trayektoriya."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for i, (h, s, nom) in enumerate(((Ph, Ps, "burchak, grad"), (Vh, Vs, "tezlik, grad/s"), (Ah, As, "tezlanish, grad/s²"))):
        ax[i].plot(T, h, label="evristik"); ax[i].plot(T, s, label="splayn"); ax[i].set_xlabel("vaqt, s"); ax[i].set_ylabel(nom)
    ax[0].plot(t, q, "ko", label="oraliq nuqtalar"); ax[0].legend(); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
