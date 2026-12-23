"""13.3-paragraf. Boshqariluvchanlik: Li qavsi (13.8) va «oldinga -- burilish -- orqaga --
burilish» manyovri bilan yon tomonga siljish (13.9) -- parallel to'xtash g'oyasi."""
import numpy as np
from mobile import g1, g2, lie_bracket, bracket_maneuver

for phi in (0.0, np.pi / 4):
    b = lie_bracket(g1, g2, np.array([phi, 0, 0]))       # (13.8)
    print(f"phi = {np.degrees(phi):.0f} gr: [g1, g2] = {np.round(b, 3)}")
res = {}
for eps in (0.2, 0.1, 0.05):
    q = bracket_maneuver(eps)                             # (13.9)
    res[eps] = q
    print(f"eps = {eps}: q = {np.round(q, 4)}, yon siljish / eps^2 = {q[2] / eps**2:.3f}")
M = np.c_[g1(np.zeros(3)), g2(np.zeros(3)), lie_bracket(g1, g2, np.zeros(3))]
print("rank [g1 g2 [g1,g2]] =", np.linalg.matrix_rank(M))
assert np.linalg.matrix_rank(M) == 3 and abs(res[0.1][2] + 0.1 * np.sin(0.1)) < 1e-6
assert abs(res[0.2][0]) < 1e-9 and abs(res[0.2][1] - 0.2 * (1 - np.cos(0.2))) < 1e-6
print("barcha sinovlar o'tdi")

def chizma():
    """Manyovr takrorlanganda robot yon tomonga siljiydi."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5)); q = np.zeros(3); eps = 0.2; Y = [q]; oxir = [q]
    for _ in range(5):
        q = q + eps * g1(q); Y.append(q); q = q + eps * g2(q); q = q - eps * g1(q); Y.append(q); q = q - eps * g2(q); oxir.append(q)
    Y, oxir = np.array(Y), np.array(oxir); ax.plot(Y[:, 1], Y[:, 2], color="gray", label="robot yo'li"); ax.plot(oxir[:, 1], oxir[:, 2], "o", color="tab:blue", label="har manyovrdan keyingi holat")
    ax.quiver(oxir[:, 1], oxir[:, 2], 1 + 0 * oxir[:, 0], 0 * oxir[:, 0], color="tab:blue", scale=18, width=0.005)
    ax.set_aspect("equal"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_title(f"eps = {eps}, 5 ta manyovr"); ax.legend(loc="lower right", fontsize=8)
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
