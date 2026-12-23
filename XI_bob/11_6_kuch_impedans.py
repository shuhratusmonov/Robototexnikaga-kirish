"""11.6-paragraf. Ishchi organ (2 kg) 0,02 m masofadan bikrligi 20 kN/m bo'lgan sirtga
yaqinlashadi. Qattiq holat boshqaruvi, impedans (11.26), PI kuch boshqaruvi (11.24)
va admittans (11.28) boshqaruvlarida kontakt kuchlarini taqqoslash."""
import numpy as np
from ctrl import sim_contact, sim_admittance

res = {}
runs = {"holat (qattiq)": sim_contact("pos"), "impedans": sim_contact("imp"),
        "kuch (PI)": sim_contact("force"), "admittans": sim_admittance()}
for name, o in runs.items():
    res[name] = (o[:, 2].max(), o[-1, 2], o[-1, 1] * 1000)
    print(f"{name:15s} F_max = {res[name][0]:6.1f} N, F(1 s) = {res[name][1]:6.2f} N,"
          f" x(1 s) = {res[name][2]:6.3f} mm")

# (11.27) impedans: muvozanatda K (xd - x) = k_e x  =>  F = K k_e xd / (K + k_e)
F_imp = 1000 * 2e4 * 0.02 / (1000 + 2e4)
print(f"impedans muvozanati (nazariy): {F_imp:.2f} N")
assert abs(res["holat (qattiq)"][1] - 200.0) < 0.1 and res["holat (qattiq)"][0] > 200
assert abs(res["impedans"][1] - F_imp) < 0.01 and res["impedans"][0] < 50
assert abs(res["kuch (PI)"][1] - 20.0) < 0.01 and res["kuch (PI)"][0] < 32
assert abs(res["admittans"][1] - F_imp) < 0.05
print("barcha sinovlar o'tdi")

def chizma():
    """To'rt boshqaruv usulidagi kontakt kuchi."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for name, o in runs.items(): ax.semilogy(o[::50, 0], np.maximum(o[::50, 2], 0.1), label=f"{name}: eng katta {o[:, 2].max():.0f} N")
    ax.set_ylim(1, 2000); ax.set_xlabel("vaqt, s"); ax.set_ylabel("kontakt kuchi, N (logarifmik)"); ax.legend(loc="upper right", fontsize=8)
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
