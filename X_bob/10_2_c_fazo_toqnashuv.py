"""10.2-paragraf. Konfiguratsiyalar fazosidagi to'siqlar va to'qnashuvni aniqlash (10.3)-(10.7)."""
import time
import numpy as np
from plan import OBS, Q0, Q1, clearance, free, edge_free, cspace_grid, sample

if __name__ == '__main__':
    d = clearance(np.array([Q0, Q1]), OBS)
    print('boshlang\'ich va oxirgi holatda eng kichik masofa, m:', d.round(4))
    assert np.allclose(d, [0.2492, 0.1700], atol=1e-4)
    th, occ = cspace_grid(OBS, 181, safe=False)
    print('C_obs ulushi (181x181):', round(occ.mean(), 3)); assert abs(occ.mean() - 0.156) < 1e-3
    s = np.linspace(0, 1, 2001)[:, None]; f = free(Q0 + s * (Q1 - Q0), OBS)
    k = np.where(~f)[0][0]; print("to'g'ri chiziq birinchi marta s =", s[k, 0], "da to'qnashadi")
    assert abs(s[k, 0] - 0.215) < 1e-9
    for r in (0.1, 0.6, 1.5): print(f'tekshirish qadami {r} rad: kesma erkin = {edge_free(Q0, Q1, OBS, r)}')
    assert not edge_free(Q0, Q1, OBS, 0.6) and edge_free(Q0, Q1, OBS, 1.5)
    rng = np.random.default_rng(0); tot = 0; miss = {0.1: 0, 0.3: 0}
    for _ in range(2000):
        a, b = sample(rng), sample(rng)
        if not (free(a, OBS)[0] and free(b, OBS)[0]): continue
        tot += 1; fine = edge_free(a, b, OBS, 0.005)
        for r in miss: miss[r] += edge_free(a, b, OBS, r) and not fine
    print('tasodifiy kesmalar:', tot, "o'tkazib yuborilgan to'qnashuvlar:", miss)
    assert tot == 1374 and miss[0.3] == 8
    Q = np.random.default_rng(1).uniform(-np.pi, np.pi, (100000, 2)); t = time.time(); clearance(Q, OBS)
    print(f'bitta konfiguratsiyani tekshirish: {(time.time() - t) / 1e5 * 1e6:.2f} mks (vektorlashgan)')
    print("barcha sinovlar o'tdi")

def chizma():
    """To'siqlar ishchi fazoda va konfiguratsiyalar fazosida; to'g'ri chiziq to'qnashadi."""
    import matplotlib.pyplot as plt
    from plan import links
    P = Q0 + np.linspace(0, 1, 101)[:, None] * (Q1 - Q0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
    o, e, u = links(P[np.linspace(0, len(P) - 1, 9).astype(int)])
    for c in OBS: ax1.add_patch(plt.Circle(c[:2], c[2], color="tab:red", alpha=0.6))
    for i in range(len(e)): ax1.plot([0, e[i, 0], u[i, 0]], [0, e[i, 1], u[i, 1]], "o-", lw=4, ms=4, color=plt.cm.viridis(i / 9), alpha=0.7)
    ax1.set_aspect("equal"); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m"); ax1.set_title("ishchi fazo: robotning ketma-ket holatlari")

    ax2.contourf(np.degrees(th), np.degrees(th), occ.T, levels=[0.5, 1.5], colors=["tab:red"], alpha=0.5)
    ax2.plot(*np.degrees(Q0), "go"); ax2.plot(*np.degrees(Q1), "b^"); ax2.set_aspect("equal")
    ax2.set_xlabel("theta1, grad"); ax2.set_ylabel("theta2, grad"); ax2.set_title("C-fazo (qizil - to'siqlar)")
    ax2.plot(np.degrees(P[:, 0]), np.degrees(P[:, 1]), "--", color="black", label="to'g'ri chiziq")
    ax2.plot(*np.degrees(Q0 + s[k, 0] * (Q1 - Q0)), "kx", ms=10, mew=3, label="birinchi to'qnashuv"); ax2.legend(loc="upper right")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
