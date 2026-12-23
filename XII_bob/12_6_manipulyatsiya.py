"""12.6-paragraf. Ushlamasdan manipulyatsiya: 1) itaruvchi bilan kontakt yopishadimi (12.16);
2) tekis patnisda (ushlamasdan) tashishda sirpanish va ag'darilishsiz eng katta tezlanish (12.17)."""
import numpy as np
from grasp import push_sticks, G

mu_p = 0.25                                   # itaruvchi va jism orasidagi ishqalanish
n = np.array([1.0, 0.0])                      # kontakt normali (itarish tomoni)
res = {}
for ang in (0, 10, 14, 20, 30):               # itarish yo'nalishining normaldan og'ishi, gradus
    d = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    res[ang] = push_sticks(d, n, mu_p)
    print(f"og'ish {ang:2d} gr: {'yopishadi' if res[ang] else 'sirpanadi'}")
print(f"konus yarim burchagi: {np.degrees(np.arctan(mu_p)):.2f} gr")
mu, w, hc = 0.5, 0.10, 0.15                   # patnis ishqalanishi, asos kengligi, og'irlik markazi balandligi
a_slide, a_tip = mu * G, G * w / (2 * hc)     # (12.17)
a_max = min(a_slide, a_tip)
print(f"a_sirp = {a_slide:.2f}, a_ag'd = {a_tip:.2f} m/s^2 -> a_max = {a_max:.2f} m/s^2")
d, S = 1.2, 1.5                               # ko'chirish masofasi (m), xavfsizlik koeffitsiyenti
T = 2 * np.sqrt(d / (a_max / S))             # bang-bang (tezlanish - sekinlanish) vaqti
print(f"{d} m ni tezlik cheklovisiz o'tish vaqti: {T:.2f} s")
assert [res[k] for k in (0, 10, 14, 20, 30)] == [True, True, True, False, False]
assert abs(a_tip - 3.27) < 0.01 and abs(T - 1.48) < 0.01
print("barcha sinovlar o'tdi")

def chizma():
    """Itarish konusi va patnisda ruxsat etilgan tezlanish."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5)); k = np.arctan(mu_p)
    ax1.fill([0, np.cos(k), np.cos(k)], [0, np.sin(k), -np.sin(k)], color="tab:orange", alpha=0.35, label="ishqalanish konusi")
    for ang, ok in res.items(): b = np.radians(ang); ax1.annotate("", (0.9 * np.cos(b), 0.9 * np.sin(b)), (0, 0), arrowprops=dict(arrowstyle="->", lw=2, color="tab:green" if ok else "tab:red")); ax1.text(0.93 * np.cos(b), 0.93 * np.sin(b), f"{ang}°", fontsize=9)
    ax1.set_xlim(-0.05, 1.1); ax1.set_ylim(-0.3, 0.6); ax1.set_aspect("equal"); ax1.legend(loc="upper left"); ax1.set_title("yashil - yopishadi, qizil - sirpanadi")
    h = np.linspace(0.03, 0.3, 200); ax2.plot(h, G * w / (2 * h), "--", label="ag'darilish"); ax2.axhline(a_slide, color="tab:orange", ls="--", label="sirpanish")
    ax2.fill_between(h, 0, np.minimum(a_slide, G * w / (2 * h)), color="tab:green", alpha=0.2, label="ruxsat etilgan"); ax2.plot(hc, a_max, "ro"); ax2.set_ylim(0, 10)
    ax2.set_xlabel("og'irlik markazi balandligi, m"); ax2.set_ylabel("tezlanish, m/s²"); ax2.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
