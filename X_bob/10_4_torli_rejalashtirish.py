"""10.4-paragraf. To'rli rejalashtirish: 2R manipulyator uchun C-fazo to'ri va A*.
Oddiy (faqat tugunlar) va kafolatli (10.7 zaxirali) to'rlar taqqoslanadi."""
import numpy as np
from plan import OBS, Q0, Q1, cspace_grid, astar, edge_free, path_length, shortcut

def plan_grid(n, safe):
    th, occ = cspace_grid(OBS, n, safe)
    i0 = tuple(np.argmin(abs(th[:, None] - Q0), 0)); i1 = tuple(np.argmin(abs(th[:, None] - Q1), 0))
    p, ne, c = astar(occ, i0, i1)
    if p is None: return None, ne, occ.mean(), None
    P = th[np.array(p)]
    ok = all(edge_free(a, b, OBS, 0.002) for a, b in zip(P[:-1], P[1:]))
    return P, ne, occ.mean(), ok

if __name__ == '__main__':
    T = {}
    for n in (91, 181, 361):
        for safe in (False, True):
            P, ne, share, ok = plan_grid(n, safe)
            L = path_length(P) if P is not None else np.nan; T[(n, safe)] = (P is not None, ok, round(L, 3))
            bor = "bor" if P is not None else "yo'q"
            print(f"n={n:3d} kafolatli={safe!s:5s}: C_obs {share:.3f}, tugunlar {ne:6d}, "
                  f"yo'l {bor}, uzluksiz tekshiruv {ok}, uzunlik {L:.3f}")
    assert T[(181, False)][:2] == (True, False) and T[(361, True)][:2] == (True, True)
    P, *_ = plan_grid(361, True)
    S = shortcut(list(P), OBS, np.random.default_rng(1), 300)
    print('qisqartirishdan keyin:', len(S), 'nuqta,', round(path_length(S), 3), 'rad')
    print("barcha sinovlar o'tdi")

def chizma():
    """To'rdagi yo'l va uning qisqartirilgani."""
    import matplotlib.pyplot as plt
    from plan import links
    th, occ = cspace_grid(OBS, 361, True); R = np.array(S)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
    o, e, u = links(P[np.linspace(0, len(P) - 1, 9).astype(int)])
    for c in OBS: ax1.add_patch(plt.Circle(c[:2], c[2], color="tab:red", alpha=0.6))
    for i in range(len(e)): ax1.plot([0, e[i, 0], u[i, 0]], [0, e[i, 1], u[i, 1]], "o-", lw=4, ms=4, color=plt.cm.viridis(i / 9), alpha=0.7)
    ax1.set_aspect("equal"); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m"); ax1.set_title("ishchi fazo: robotning ketma-ket holatlari")

    ax2.contourf(np.degrees(th), np.degrees(th), occ.T, levels=[0.5, 1.5], colors=["tab:red"], alpha=0.5)
    ax2.plot(*np.degrees(Q0), "go"); ax2.plot(*np.degrees(Q1), "b^"); ax2.set_aspect("equal")
    ax2.set_xlabel("theta1, grad"); ax2.set_ylabel("theta2, grad"); ax2.set_title("C-fazo (qizil - to'siqlar)")
    ax2.plot(np.degrees(P[:, 0]), np.degrees(P[:, 1]), color="black", label=f"A* yo'li, {path_length(P):.2f} rad")
    ax2.plot(np.degrees(R[:, 0]), np.degrees(R[:, 1]), "o-", color="tab:blue", label=f"qisqartirilgan, {path_length(S):.2f} rad"); ax2.legend(loc="lower right", fontsize=8)
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
