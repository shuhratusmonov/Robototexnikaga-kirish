"""6.2-paragraf. Tekis 2R va 3R manipulyatorlar: (6.4)-(6.7)."""
import numpy as np
from ik_planar import ik_2R, fk_2R, ik_3R, fk_3R, wrap, L1, L2, L3

if __name__ == '__main__':
    for e in (1, -1):
        th = ik_3R(0.50, 0.35, np.radians(30), e)
        print('3R yechim:', np.degrees(th).round(2))
        assert np.allclose(fk_3R(th), [0.50, 0.35, np.radians(30)])
    assert np.allclose(np.degrees(ik_3R(0.50, 0.35, np.radians(30), 1)), [0.04, 87.40, -57.44], atol=0.01)
    try:
        ik_2R(0.9, 0.0)
        raise AssertionError
    except ValueError as err:
        print('kutilgan xato:', err)
    rng = np.random.default_rng(1)
    for _ in range(1000):
        t = rng.uniform(-np.pi, np.pi, 3); x, y, phi = fk_3R(t)
        cand = [ik_3R(x, y, phi, e) for e in (1, -1)]
        assert any(np.allclose(wrap(c - t), 0, atol=1e-7) for c in cand)
    print("barcha sinovlar o'tdi")

def chizma():
    """3R manipulyator uchun ikki yechim."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for e, c, nom in ((1, "tab:blue", "tirsak pastda"), (-1, "tab:orange", "tirsak yuqorida")):
        q = np.cumsum(ik_3R(0.50, 0.35, np.radians(30), e)); L = np.array([L1, L2, L3])
        P = np.vstack([np.zeros(2), np.cumsum(np.c_[L * np.cos(q), L * np.sin(q)], axis=0)])
        ax.plot(P[:, 0], P[:, 1], "o-", color=c, lw=5, mfc="white", label=nom)
    ax.plot(0.50, 0.35, "rx", ms=12, mew=3, label="nishon"); ax.set_aspect("equal"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_ylim(-0.05, 0.55); ax.legend(loc="upper left")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
