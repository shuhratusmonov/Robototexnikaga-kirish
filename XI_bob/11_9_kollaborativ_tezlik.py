"""11.9-paragraf. Quvvat va kuchni cheklash (PFL) rejimidagi kollaborativ robot uchun
ruxsat etilgan nisbiy tezlik (ISO/TS 15066, A ilova): v = F / sqrt(mu k) (11.33)-(11.34)."""
import numpy as np

M, mL = 30.0, 5.0                       # robotning harakatlanuvchi massasi, yuk (kg)
mR = M / 2 + mL                         # (11.33) robotning effektiv massasi
body = {"qo'l (kaft)": (140, 75, 0.6),     # F_kvazistatik (N), k (N/mm), m_H (kg)
        "ko'krak": (140, 25, 40.0),
        "yuqori qo'l, tirsak": (150, 30, 3.0)}
v = {}
for name, (F, k, mH) in body.items():
    mu = 1 / (1 / mH + 1 / mR)                       # (11.33) keltirilgan massa
    v[name] = 2 * F / np.sqrt(mu * k * 1000)         # (11.34), tranzient kuch = 2F
    print(f"{name:19s} mu = {mu:6.3f} kg, v_max = {v[name]:5.3f} m/s")
d = 0.8                                   # odam bo'lishi mumkin bo'lgan uchastka, m
for vv in (1.5, min(v.values())):
    print(f"v = {vv:5.3f} m/s da {d} m uchastka vaqti {d / vv:5.2f} s")
assert abs(v["qo'l (kaft)"] - 1.340) < 2e-3 and abs(v["ko'krak"] - 0.485) < 1e-3
assert abs(v["yuqori qo'l, tirsak"] - 1.072) < 2e-3
print("barcha sinovlar o'tdi")

def chizma():
    """Tana qismlari bo'yicha ruxsat etilgan tezlik."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5)); eng = min(v.values())
    ax.bar_label(ax.bar(list(v), list(v.values()), color=["tab:red" if i == eng else "tab:blue" for i in v.values()]), fmt="%.2f")
    ax.set_ylabel("ruxsat etilgan tezlik, m/s"); ax.set_title("qizil - butun katak uchun hal qiluvchi chegara")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
