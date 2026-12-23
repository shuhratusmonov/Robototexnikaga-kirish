"""6.9-paragraf. Uchastka joylashuvi: material oqimi xarajati (6.34)."""
import numpy as np, itertools
FT = np.array([[0, 40, 10, 0], [0, 0, 35, 15], [5, 0, 0, 45], [0, 0, 0, 0]])   # smenadagi tashishlar: ombor, kesish, robot katagi, qadoqlash
def xarajat(pos, c=0.02):                                          # (6.34): sum f_ij d_ij c
    P = np.array(pos, float); D = np.abs(P[:, None, :] - P[None, :, :]).sum(-1)   # to'g'ri burchakli masofa, m
    return c * (FT * D).sum()
JOY = [(0, 0), (12, 0), (24, 0), (12, 10)]                         # to'rtta joy, m
if __name__ == '__main__':
    hozir = xarajat([JOY[i] for i in (1, 0, 3, 2)])
    best = min(itertools.permutations(range(4)), key=lambda p: xarajat([JOY[i] for i in p]))
    yangi = xarajat([JOY[i] for i in best])
    print('hozirgi: %.1f $/smena; eng yaxshi %s: %.1f $/smena; yillik tejam %.0f $' % (hozir, best, yangi, (hozir - yangi) * 500))
    assert abs(hozir - 55.0) < 1e-9 and abs(yangi - 45.6) < 1e-9
    print("barcha sinovlar o'tdi")

def chizma():
    """Joriy va eng yaxshi joylashuvdagi material oqimlari."""
    import matplotlib.pyplot as plt
    nom = ["ombor", "kesish", "robot katagi", "qadoqlash"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax_i, p, sarl in ((ax[0], (1, 0, 3, 2), f"joriy: {hozir:.1f} $/smena"), (ax[1], best, f"eng yaxshi: {yangi:.1f} $/smena")):
        P = [JOY[i] for i in p]
        for i in range(4):
            for j in range(4):
                if FT[i, j]: ax_i.annotate("", P[j], P[i], arrowprops=dict(arrowstyle="->", lw=FT[i, j] / 8, color="tab:blue", alpha=0.6, connectionstyle="arc3,rad=0.15", shrinkA=18, shrinkB=18))
        for (x, y), n in zip(P, nom): ax_i.text(x, y, n, ha="center", va="center", bbox=dict(boxstyle="round", fc="lightyellow"))
        ax_i.set_xlim(-5, 29); ax_i.set_ylim(-4, 14); ax_i.set_aspect("equal"); ax_i.set_title(sarl); ax_i.set_xlabel("x, m")
    ax[0].set_ylabel("y, m")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
