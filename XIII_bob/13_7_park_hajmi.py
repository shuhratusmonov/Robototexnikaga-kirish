"""13.7-paragraf. AGV/AMR parki hajmini hisoblash (13.17): bitta tashish sikli vaqti, ish yuki,
bitta robotning mavjud vaqti va kerakli robotlar soni; talab o'zgarishiga sezgirlik."""
import numpy as np

def fleet(Rf, Ld=150.0, Le=120.0, v=60.0, Tl=0.5, Tu=0.5, A=0.90, Tf=0.85, E=1.0):
    """Rf -- soatiga yetkazishlar, Ld/Le -- yukli/bo'sh o'rtacha masofa (m), v -- tezlik (m/min),
    Tl/Tu -- yuklash/tushirish (min), A -- mavjudlik, Tf -- harakat samaradorligi, E -- ishchi samaradorligi."""
    Tc = Tl + Ld / v + Tu + Le / v          # bitta sikl, min
    WL = Rf * Tc                            # soatlik ish yuki, min
    AT = 60 * A * Tf * E                    # bitta robotning soatlik mavjud vaqti, min
    return Tc, WL, AT, WL / AT, int(np.ceil(WL / AT - 1e-9))   # (13.17)

res = {}
for Rf in (20, 40, 60):
    Tc, WL, AT, nr, n = fleet(Rf); res[Rf] = (nr, n)
    print(f"R_f = {Rf}/soat: T_c = {Tc:.2f} min, WL = {WL:.0f} min/soat, AT = {AT:.1f} min/soat,"
          f" n = {nr:.2f} -> {n} ta robot, yuklanish {nr / n * 100:.0f} %")
for A in (0.70, 0.90, 0.98):
    print(f"A = {A:.2f}: R_f = 40 uchun {fleet(40, A=A)[4]} ta robot")
assert abs(res[40][0] - 4.793) < 1e-3 and [res[k][1] for k in (20, 40, 60)] == [3, 5, 8]
assert fleet(40, A=0.70)[4] == 7
print("barcha sinovlar o'tdi")

def chizma():
    """Talabga qarab kerakli robotlar soni."""
    import matplotlib.pyplot as plt
    t = np.arange(5, 81); fig, ax = plt.subplots(figsize=(7, 4.5))
    for A, c in ((0.70, "tab:red"), (0.90, "tab:blue"), (0.98, "tab:green")): ax.step(t, [fleet(i, A=A)[4] for i in t], where="mid", color=c, label=f"mavjudlik A = {A:.2f}")
    ax.plot(list(res), [q[1] for q in res.values()], "ko"); ax.set_xlabel("yetkazishlar soni, 1/soat"); ax.set_ylabel("robotlar soni"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
