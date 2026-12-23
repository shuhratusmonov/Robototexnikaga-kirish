"""10.8-paragraf. Katak maketi: himoya vositasigacha xavfsizlik masofasi (ISO 13855) va maydon (10.24)-(10.26)."""
import numpy as np

def safety_distance(T, d=14.0):
    """(10.24): S = K T + C, mm. C = 8 (d - 14) -- yorug'lik pardasi (d <= 40 mm) uchun.
    Avval K = 2000 mm/s; S > 500 mm chiqsa, K = 1600 mm/s bilan qayta hisoblanadi (kamida 500 mm)."""
    C = max(0.0, 8 * (d - 14)); S = 2000 * T + C
    if S > 500: S = max(500.0, 1600 * T + C)
    return max(S, 100.0)

def cell_area(S_mm, R=1.05):
    """(10.26): to'rt tomoni himoyalangan kvadrat katak maydoni (yuqori baho), m^2."""
    return (2 * (R + S_mm / 1000))**2

if __name__ == '__main__':
    rows = []
    for t_stop in (0.36, 0.20):
        T = 0.015 + 0.025 + t_stop                     # (10.25): parda + xavfsizlik kontrolleri + robot to'xtashi
        for d in (14, 30):
            S = safety_distance(T, d); A = cell_area(S); rows.append((t_stop, d, S, A))
            print(f't_stop = {t_stop:.2f} s, d = {d} mm: T = {T:.2f} s, S = {S:.0f} mm, katak maydoni {A:.2f} m2')
    S0, S1 = rows[0][2], rows[2][2]
    dA = cell_area(S0) - cell_area(S1)
    print(f"to'xtash vaqtini 0,36 -> 0,20 s ga kamaytirish: maydon {dA:.2f} m2 kichrayadi, "
          f"{dA*150:.0f} $/yil (150 $/m2 yil)")
    assert np.allclose([S0, rows[1][2], S1], [640, 768, 480])
    assert abs(cell_area(S0) - 11.42) < 0.01 and abs(dA - 2.06) < 0.01
    print("barcha sinovlar o'tdi")

def chizma():
    """Xavfsizlik masofasining robot to'xtash vaqtiga bog'liqligi."""
    import matplotlib.pyplot as plt
    t = np.linspace(0.05, 0.6, 300); fig, ax = plt.subplots(figsize=(7, 4.5))
    for d, c in ((14, "tab:blue"), (30, "tab:orange")):
        ax.plot(t, [safety_distance(0.04 + i, d) for i in t], color=c, label=f"parda aniqligi d = {d} mm")
        ax.plot([r[0] for r in rows if r[1] == d], [r[2] for r in rows if r[1] == d], "o", color=c)
    ax.set_xlabel("robotning to'xtash vaqti, s"); ax.set_ylabel("xavfsizlik masofasi S, mm"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
