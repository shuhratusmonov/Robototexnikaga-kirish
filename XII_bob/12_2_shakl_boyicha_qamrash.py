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
