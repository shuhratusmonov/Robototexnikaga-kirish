"""10.5-paragraf. Tanlamaga asoslangan rejalashtirgichlar: RRT, RRT-Connect va PRM (10.12)-(10.14).
30 ta tasodifiy urug' bo'yicha statistika."""
import time
import numpy as np
from plan import OBS, Q0, Q1, rrt, rrt_connect, prm, prm_query, path_length

def stats(n=30):
    R = {'RRT': [], 'RRT-Connect': []}
    for seed in range(n):
        t = time.perf_counter(); p, V, P, k = rrt(Q0, Q1, OBS, np.random.default_rng(seed))
        R['RRT'].append((p is not None, len(V), path_length(p) if p else np.nan, time.perf_counter() - t))
        t = time.perf_counter(); p, nv, k = rrt_connect(Q0, Q1, OBS, np.random.default_rng(seed))
        R['RRT-Connect'].append((p is not None, nv, path_length(p) if p else np.nan, time.perf_counter() - t))
    return {k: np.array(v, float) for k, v in R.items()}

if __name__ == '__main__':
    R = stats()
    for k, a in R.items():
        print(f"{k:12s}: muvaffaqiyat {a[:, 0].mean():.0%}, tugunlar (mediana) {np.median(a[:, 1]):.0f}, "
              f"uzunlik {np.median(a[:, 2]):.2f} rad, vaqt {np.median(a[:, 3])*1e3:.0f} ms")
    assert R['RRT'][:, 0].all() and R['RRT-Connect'][:, 0].all()
    assert np.median(R['RRT-Connect'][:, 1]) < np.median(R['RRT'][:, 1]) / 3
    rng = np.random.default_rng(1); t = time.perf_counter(); V, E = prm(OBS, rng, 300, 10); tb = time.perf_counter() - t
    t = time.perf_counter(); p, c = prm_query(V, E, Q0, Q1, OBS); tq = time.perf_counter() - t
    print(f"PRM: 300 tugun, {sum(len(e) for e in E)//2} qirra, qurish {tb*1e3:.0f} ms, so'rov {tq*1e3:.1f} ms, uzunlik {c:.2f} rad")
    assert p is not None and abs(c - 6.719) < 0.01
    print("barcha sinovlar o'tdi")

def chizma():
    """RRT daraxti va PRM xaritasi konfiguratsiyalar fazosida."""
    import matplotlib.pyplot as plt
    from plan import cspace_grid
    th, occ = cspace_grid(OBS, 181, False); yol, T, ota, _ = rrt(Q0, Q1, OBS, np.random.default_rng(0))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True)
    qirra = ([(T[i], T[ota[i]]) for i in range(1, len(T))], [(V[i], V[e[0]]) for i in range(len(V)) for e in E[i]])
    for ax_i, qr, y, nom in zip(ax, qirra, (yol, p), (f"RRT: {len(T)} tugun", "PRM: 300 tugun")):
        ax_i.contourf(np.degrees(th), np.degrees(th), occ.T, levels=[0.5, 1.5], colors=["tab:red"], alpha=0.5)
        for a, b in qr: ax_i.plot(np.degrees([a[0], b[0]]), np.degrees([a[1], b[1]]), color="gray", lw=0.6)
        y = np.degrees(np.array(y)); ax_i.plot(y[:, 0], y[:, 1], color="tab:blue", lw=3); ax_i.plot(*np.degrees(Q0), "go"); ax_i.plot(*np.degrees(Q1), "b^")
        ax_i.set_aspect("equal"); ax_i.set_title(nom); ax_i.set_xlabel("theta1, grad")
    ax[0].set_ylabel("theta2, grad")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
