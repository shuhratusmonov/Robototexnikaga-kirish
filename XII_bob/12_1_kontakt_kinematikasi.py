"""12.1-paragraf. Kontakt kinematikasi: stol ustidagi jismning (B -- qo'zg'almas stol) ikki chekka
nuqtasidagi kontakt holatlarini tezlik vinti bo'yicha aniqlash (12.1)-(12.3).
Holatlar: R -- dumalash/yopishish, S -- sirpanish, B -- ajralish, X -- kirib ketish."""
import numpy as np
from grasp import contact_mode

n = np.array([0.0, 1.0])                 # stol normali (yuqoriga)
P = [np.array([0.0, 0.0]), np.array([0.1, 0.0])]   # jism asosining chap va o'ng burchaklari, m
cases = {"tinch": (0, 0, 0), "o'ngga siljish": (0, 0.1, 0), "ko'tarish": (0, 0, 0.1),
         "chap burchak atrofida ag'darish": (1.0, 0, 0),
         "ag'darish + siljish": (1.0, 0.05, 0), "o'ng burchak atrofida ag'darish": (-1.0, 0, 0.1),
         "pastga bosish": (0, 0, -0.1)}
res = {}
for name, V in cases.items():
    res[name] = "".join(contact_mode(np.array(V, float), np.zeros(3), p, n) for p in P)
    print(f"{name:34s} V = {V}: {res[name]}")
assert res["tinch"] == "RR" and res["o'ngga siljish"] == "SS" and res["ko'tarish"] == "BB"
assert res["chap burchak atrofida ag'darish"] == "RB" and res["ag'darish + siljish"] == "SB"
assert res["o'ng burchak atrofida ag'darish"] == "BR" and res["pastga bosish"] == "XX"
print("barcha sinovlar o'tdi")

def chizma():
    """Yetti harakat: burchaklarning tezligi va kontakt holati."""
    import matplotlib.pyplot as plt
    from grasp import point_vel
    rang = {"R": "tab:green", "S": "tab:orange", "B": "tab:blue", "X": "tab:red"}; nom = {"R": "dumalash", "S": "sirpanish", "B": "ajralish", "X": "mumkin emas"}
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.5)); quti = np.array([[0, 0], [0.1, 0], [0.1, 0.07], [0, 0.07], [0, 0]])
    for ax, (name, V) in zip(axs.flat, cases.items()):
        ax.axhspan(-0.03, 0, color="lightgray"); ax.plot(*quti.T, "--", color="gray", lw=1)
        yangi = quti + 0.25*np.array([point_vel(V, q) for q in quti]); ax.fill(*yangi.T, color="tab:blue", alpha=0.2)   # 0,25 s dan keyin (chiziqli)
        for q, h in zip(P, res[name]):
            u = 0.25*point_vel(V, q); ax.plot(*q, "o", color=rang[h], ms=11)
            if np.linalg.norm(u) > 0: ax.annotate("", q + u, q, arrowprops=dict(arrowstyle="->", color=rang[h], lw=2.5))
        ax.set_title(f"{name}: {res[name]}", fontsize=9); ax.set_xlim(-0.04, 0.16); ax.set_ylim(-0.035, 0.125); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax = axs.flat[-1]; ax.axis("off")
    for i, h in enumerate("RSBX"): ax.plot(0.1, 0.8 - 0.2*i, "o", color=rang[h], ms=11); ax.text(0.2, 0.8 - 0.2*i, f"{h} - {nom[h]}", va="center")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
