"""12.2-paragraf. Ishqalanishsiz kontaktlar bilan shakl bo'yicha qamrash (form closure):
tomoni 0,1 m kvadrat uchun uch xil kontaktlar to'plami (12.4)-(12.7)."""
import numpy as np
from grasp import wrench, form_closure

a = 0.05
sets = {"3 ta kontakt": [((a, 0.02), (-1, 0)), ((-a, -0.02), (1, 0)), ((0.02, a), (0, -1))],
        "4 ta, markazdan o'tadi": [((a, 0), (-1, 0)), ((-a, 0), (1, 0)), ((0, a), (0, -1)), ((0, -a), (0, 1))],
        "4 ta, siljitilgan": [((a, 0.02), (-1, 0)), ((-a, -0.02), (1, 0)), ((0.02, a), (0, -1)), ((-0.02, -a), (0, 1))]}
res = {}
for name, C in sets.items():
    F = np.array([wrench(np.array(p), n) for p, n in C]).T
    ok, k = form_closure(C); res[name] = ok
    print(f"{name:24s} rank F = {np.linalg.matrix_rank(F)}, qamrash: {ok}", "" if k is None else f"k = {k}")
print("4-to'plam kuch vintlari (m_z, f_x, f_y):\n", np.array([wrench(np.array(p), n) for p, n in sets["4 ta, siljitilgan"]]))
assert res == {"3 ta kontakt": False, "4 ta, markazdan o'tadi": False, "4 ta, siljitilgan": True}
print("barcha sinovlar o'tdi")

def chizma():
    """Kvadratni uch xil kontaktlar to'plami bilan qamrash."""
    import matplotlib.pyplot as plt
    def kvadrat(ax):
        ax.fill([-a, a, a, -a], [-a, -a, a, a], color="tab:blue", alpha=0.25)
        ax.set_xlim(-0.11, 0.11); ax.set_ylim(-0.11, 0.11); ax.set_aspect("equal"); ax.set_xlabel("x, m")

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.8))
    for ax_i, (name, C) in zip(ax, sets.items()):
        kvadrat(ax_i)
        for q, n in C: q, n = np.array(q), np.array(n); ax_i.annotate("", q, q - 0.045 * n, arrowprops=dict(arrowstyle="->", color="tab:red", lw=2.5)); ax_i.axline(q, q + n, color="gray", ls=":", lw=1)
        ax_i.set_title(f"{name}: {'qamraydi' if res[name] else 'qamramaydi'}", color="tab:green" if res[name] else "tab:red", fontsize=10)
    ax[0].set_ylabel("y, m"); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
