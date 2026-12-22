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
            print(f"n={n:3d} kafolatli={safe!s:5s}: C_obs {share:.3f}, tugunlar {ne:6d}, "
                  f"yo'l {"bor" if P is not None else "yo'q"}, uzluksiz tekshiruv {ok}, uzunlik {L:.3f}")
    assert T[(181, False)][:2] == (True, False) and T[(361, True)][:2] == (True, True)
    P, *_ = plan_grid(361, True)
    S = shortcut(list(P), OBS, np.random.default_rng(1), 300)
    print('qisqartirishdan keyin:', len(S), 'nuqta,', round(path_length(S), 3), 'rad')
    print("barcha sinovlar o'tdi")
