"""6.1-paragraf. Yechimlarning mavjudligi va ko'pligi: (6.2), 6.1-rasm."""
import numpy as np
from ik_planar import ik_2R, fk_2R, n_solutions, wrap, L1, L2

LIM = np.radians([[-10, 170], [-150, 150]])

def choose(sols, current):
    ok = [s for s in sols if all(LIM[i, 0] <= s[i] <= LIM[i, 1] for i in range(2))]
    return min(ok, key=lambda s: np.abs(wrap(np.array(s) - current)).sum()) if ok else None

if __name__ == '__main__':
    sols = [np.array(ik_2R(0.5, 0.3, e)) for e in (1, -1)]
    for s in sols:
        print(np.degrees(s).round(2)); assert np.allclose(fk_2R(*s), [0.5, 0.3])
    best = choose(sols, np.radians([50, -60]))
    print('tanlandi:', np.degrees(best).round(2))
    assert np.allclose(np.degrees(best), [59.45, -67.98], atol=0.01)
    assert n_solutions(0.5, 0.3) == 2 and n_solutions(0.7, 0) == 1 and n_solutions(0.05, 0) == 0
    rng = np.random.default_rng(0)
    for _ in range(1000):
        t = rng.uniform(-np.pi, np.pi, 2); x, y = fk_2R(*t)
        cand = [ik_2R(x, y, e) for e in (1, -1)]
        assert any(np.allclose(wrap(np.array(c) - t), 0, atol=1e-7) for c in cand)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        a = np.linspace(0, 2*np.pi, 300); fig, ax = plt.subplots(figsize=(5, 5))
        for r in (abs(L1 - L2), L1 + L2): ax.plot(r*np.cos(a), r*np.sin(a), 'k')
        for s, c in zip(sols, ('C0', 'C1')):
            p1 = L1*np.array([np.cos(s[0]), np.sin(s[0])]); ax.plot([0, p1[0], 0.5], [0, p1[1], 0.3], 'o-', color=c)
        ax.set_aspect('equal'); fig.savefig('6_1_ishchi_fazo.png', dpi=150)
    except ImportError:
        pass
    print("barcha sinovlar o'tdi")
