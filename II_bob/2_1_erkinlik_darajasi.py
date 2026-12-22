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
