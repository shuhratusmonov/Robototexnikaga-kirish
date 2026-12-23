"""12.3-paragraf. Ishqalanishli ikki barmoqli ushlash: kontaktlar kvadratning qarama-qarshi
tomonlarida, siljish e (m) va ishqalanish koeffitsiyenti mu ga qarab kuch bo'yicha qamrash
(12.8)-(12.10) va Nguyen sharti."""
import numpy as np
from grasp import force_closure, antipodal_ok

a = 0.05
rows = []
for mu in (0.1, 0.3, 0.5):
    for e in (0.0, 0.01, 0.02):
        C = [((a, e), (-1, 0)), ((-a, -e), (1, 0))]
        fc = force_closure(C, mu)[0]; ap = antipodal_ok(C[0][0], C[0][1], C[1][0], C[1][1], mu)
        ang = np.degrees(np.arctan(2 * e / (2 * a)))
        rows.append((mu, e, fc)); assert fc == ap
        print(f"mu = {mu:.1f} (konus {np.degrees(np.arctan(mu)):4.1f} gr), e = {e*1000:2.0f} mm,"
              f" chiziq burchagi {ang:4.1f} gr: qamrash {fc}")
assert [r[2] for r in rows] == [True, False, False, True, True, False, True, True, True]
print("barcha sinovlar o'tdi")

def chizma():
    """Ishqalanish konuslari va kontaktlarni tutashtiruvchi chiziq."""
    import matplotlib.pyplot as plt
    def kvadrat(ax):
        ax.fill([-a, a, a, -a], [-a, -a, a, a], color="tab:blue", alpha=0.25)
        ax.set_xlim(-0.11, 0.11); ax.set_ylim(-0.11, 0.11); ax.set_aspect("equal"); ax.set_xlabel("x, m")

    from grasp import cone_edges
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.8)); e = 0.02
    for ax_i, mu in zip(ax, (0.1, 0.3, 0.5)):
        kvadrat(ax_i); ok = [r[2] for r in rows if r[:2] == (mu, e)][0]
        for q, n in (((a, e), (-1, 0)), ((-a, -e), (1, 0))): u, v = cone_edges(n, mu); ax_i.fill(*np.array([q, q + 0.1 * u, q + 0.1 * v]).T, color="tab:orange", alpha=0.45); ax_i.plot(*q, "ko")
        ax_i.plot([a, -a], [e, -e], "k--", lw=1); ax_i.set_title(f"mu = {mu}, e = 20 mm: {'qamraydi' if ok else 'qamramaydi'}", color="tab:green" if ok else "tab:red")
    ax[0].set_ylabel("y, m"); fig.tight_layout()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
