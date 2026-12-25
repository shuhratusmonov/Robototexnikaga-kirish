"""Robototexnikaga kirish darsligi, 1.2-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import math

def cagr(n0, nk, k):
    """O'rtacha yillik o'sish sur'ati (1.5)."""
    return (nk / n0) ** (1 / k) - 1

def robot_density(n_robots, n_workers):
    """Robot zichligi (1.4): 10 000 xodimga to'g'ri keladigan robotlar."""
    return n_robots / n_workers * 10_000

r = cagr(248, 587, 10)
rho = robot_density(60, 1250)
need = math.ceil(1066 * 1250 / 10_000)
print(f"r = {100*r:.1f} %, rho = {rho:.0f}, "
      f"kerak = {need}, qo'shimcha = {need - 60}")

assert math.isclose(248 * (1 + r) ** 10, 587)   # teskari tekshiruv
assert robot_density(need, 1250) >= 1066 > robot_density(need - 1, 1250)
print("barcha sinovlar o'tdi")

def chizma():
    """Robotlar soni o'sishi va robot zichligi."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    k = list(range(11))
    ax1.plot(k, [248 * (1 + r)**i for i in k], "o-", label=f"yiliga {100*r:.1f} % o'sish")
    ax1.plot([0, 10], [248, 587], "--", color="gray", label="to'g'ri chiziq")
    ax1.set_xlabel("yil"); ax1.set_ylabel("robotlar soni"); ax1.set_title("o'rtacha yillik o'sish sur'ati"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot([0, 160], [0, robot_density(160, 1250)], color="tab:blue")
    ax2.axhline(1066, color="tab:red", ls="--", label="maqsad: 1066")
    for n, c, nom in ((60, "tab:orange", "hozir"), (need, "tab:green", "kerak")):
        ax2.plot(n, robot_density(n, 1250), "o", color=c, ms=9, label=f"{nom}: {n} ta robot, zichlik {robot_density(n, 1250):.0f}")
    ax2.set_xlabel("robotlar soni (1250 xodimga)"); ax2.set_ylabel("10 000 xodimga robotlar"); ax2.set_title("robot zichligi"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
