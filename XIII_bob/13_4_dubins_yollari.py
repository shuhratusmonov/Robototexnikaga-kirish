"""13.4-paragraf. Nogolonom robot uchun harakatni rejalashtirish: Dubins mashinasining CSC turidagi
yo'llari (13.10), eng qisqasini tanlash va simulyatsiya bilan tekshirish."""
import numpy as np
from mobile import dubins_csc, follow_csc, wrap

start, goal, rho = (0.0, 0.0, 0.0), (4.0, 3.0, np.pi / 2), 1.0
P = dubins_csc(start, goal, rho)                         # (13.10)
for t, (L, segs) in sorted(P.items(), key=lambda kv: kv[1][0]):
    qe, _ = follow_csc(start, t, segs, rho)
    print(f"{t}: uzunlik {L:6.3f} m, yoylar {np.degrees(segs[0]):6.1f} / {np.degrees(segs[2]):6.1f} gr,"
          f" to'g'ri {segs[1]:.3f} m; oxiri {np.round(qe[:2], 3)}")
best = min(P, key=lambda t: P[t][0])
print("eng qisqa:", best, round(P[best][0], 3), "m")
for rr in (0.5, 1.0, 1.5):
    print(f"rho = {rr}: eng qisqa CSC {min(v[0] for v in dubins_csc(start, goal, rr).values()):.3f} m")
assert best == 'LSL' and abs(P['LSL'][0] - 5.176) < 1e-3
for t, (L, segs) in P.items():
    qe, _ = follow_csc(start, t, segs, rho); assert np.allclose(qe[:2], goal[:2], atol=1e-3) and abs(wrap(qe[2] - goal[2])) < 1e-6
print("barcha sinovlar o'tdi")

def chizma():
    """CSC turidagi to'rtta Dubins yo'li."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 6))
    for t, (L, segs) in sorted(P.items(), key=lambda kv: kv[1][0]):
        y = np.array(follow_csc(start, t, segs, rho)[1]); ax.plot(y[:, 0], y[:, 1], lw=3.5 if t == best else 1.3, label=f"{t}: {L:.2f} m")
    for q in (start, goal): ax.quiver(q[0], q[1], np.cos(q[2]), np.sin(q[2]), scale=12, width=0.008, zorder=5)
    ax.set_aspect("equal"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
