"""Robototexnikaga kirish darsligi, 2.1-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np
from itertools import combinations

def rigid_dof(n_points, dim, seed=1):
    """Qattiq jism nuqtalari: erkinlik darajasi = koordinatalar - rang(J)."""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n_points, dim))          # umumiy holatdagi nuqtalar
    rows = []
    for i, j in combinations(range(n_points), 2):  # barcha masofa cheklovlari
        r = np.zeros(n_points * dim)
        r[i*dim:(i+1)*dim] = 2*(p[i] - p[j])
        r[j*dim:(j+1)*dim] = -2*(p[i] - p[j])
        rows.append(r)
    J = np.array(rows)
    return n_points*dim - np.linalg.matrix_rank(J)

for dim, n in [(2, 3), (2, 5), (3, 3), (3, 4), (3, 6)]:
    print(f"{dim}D, {n} ta nuqta: erkinlik darajasi = {rigid_dof(n, dim)}")

assert rigid_dof(3, 2) == 3 and rigid_dof(4, 3) == 6
print("barcha sinovlar o'tdi")

def chizma():
    """Nuqtalar ko'paysa ham, qattiq jismning erkinlik darajasi o'zgarmaydi."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, dim, chek in ((axs[0], 2, 3), (axs[1], 3, 6)):
        n = np.arange(2, 9); d = [rigid_dof(k, dim) for k in n]
        ax.bar(n, n*dim, color="lightgray", label="hamma koordinatalar")
        ax.bar(n, d, color="tab:blue", label="erkinlik darajasi")
        for k, v in zip(n, d): ax.text(k, v + 0.3, v, ha="center", color="tab:blue")
        ax.axhline(chek, color="tab:red", ls="--", lw=1, label=f"{chek} ta")
        ax.set_title("tekislikda" if dim == 2 else "fazoda"); ax.set_xlabel("jismdagi nuqtalar soni"); ax.legend(loc="upper left")
    axs[0].set_ylabel("sonlar soni"); fig.suptitle("kulrang qism - masofa cheklovlari olib qo'yadigan sonlar")
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
