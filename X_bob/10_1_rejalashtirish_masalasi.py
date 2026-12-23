"""10.1-paragraf. Rejalashtirish masalasi va rejalashtirgich xossalari: rezolyutsiya bo'yicha
to'liqlik. Bir xil masala turli to'r qadamlarida yechiladi; qo'pol to'rda yo'l topilmaydi."""
import numpy as np
from plan import OBS, Q0, Q1, cspace_grid, astar, free

def solve(n, safe=True):
    th, occ = cspace_grid(OBS, n, safe)
    i0 = tuple(np.argmin(abs(th[:, None] - Q0), 0)); i1 = tuple(np.argmin(abs(th[:, None] - Q1), 0))
    p, ne, c = astar(occ, i0, i1)
    return p is not None, ne, c * (th[1] - th[0])

if __name__ == '__main__':
    assert free(Q0, OBS)[0] and free(Q1, OBS)[0]
    res = {}
    for n in (31, 91, 181, 361):
        ok, ne, L = solve(n); res[n] = ok
        print(f"to'r {n}x{n} (qadam {360/(n-1):.1f} gradus): yo'l {'topildi' if ok else 'topilmadi'}, "
              f"ochilgan tugunlar {ne}, uzunlik {L:.3f} rad")
    assert res == {31: False, 91: False, 181: False, 361: True}
    print("barcha sinovlar o'tdi")

def chizma():
    """Topilgan yo'l ishchi fazoda va konfiguratsiyalar fazosida."""
    import matplotlib.pyplot as plt
    from plan import links
    th, occ = cspace_grid(OBS, 361, True)
    i0, i1 = (tuple(np.argmin(abs(th[:, None] - q), 0)) for q in (Q0, Q1))
    P = th[np.array(astar(occ, i0, i1)[0])]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
    o, e, u = links(P[np.linspace(0, len(P) - 1, 9).astype(int)])
    for c in OBS: ax1.add_patch(plt.Circle(c[:2], c[2], color="tab:red", alpha=0.6))
    for i in range(len(e)): ax1.plot([0, e[i, 0], u[i, 0]], [0, e[i, 1], u[i, 1]], "o-", lw=4, ms=4, color=plt.cm.viridis(i / 9), alpha=0.7)
    ax1.set_aspect("equal"); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m"); ax1.set_title("ishchi fazo: robotning ketma-ket holatlari")

    ax2.contourf(np.degrees(th), np.degrees(th), occ.T, levels=[0.5, 1.5], colors=["tab:red"], alpha=0.5)
    ax2.plot(*np.degrees(Q0), "go"); ax2.plot(*np.degrees(Q1), "b^"); ax2.set_aspect("equal")
    ax2.set_xlabel("theta1, grad"); ax2.set_ylabel("theta2, grad"); ax2.set_title("C-fazo (qizil - to'siqlar)")
    ax2.plot(np.degrees(P[:, 0]), np.degrees(P[:, 1]), color="black", lw=2)
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
