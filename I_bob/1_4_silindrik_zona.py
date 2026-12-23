"""Robototexnikaga kirish darsligi, 1.4-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

R_MIN, R_MAX, Z_MIN, Z_MAX = 0.30, 1.00, 0.20, 1.00
PHI_MIN, PHI_MAX = np.radians(-150), np.radians(150)

def volume():
    """Silindrik robot ish zonasi hajmi (1.9)."""
    return (PHI_MAX - PHI_MIN)/2 * (R_MAX**2 - R_MIN**2) * (Z_MAX - Z_MIN)

def reachable(x, y, z):
    """Nuqtaning ish zonasiga tegishliligi (1.10)."""
    r, phi = np.hypot(x, y), np.arctan2(y, x)
    return (R_MIN <= r <= R_MAX) and (PHI_MIN <= phi <= PHI_MAX) \
        and (Z_MIN <= z <= Z_MAX)

print(f"V = {volume():.3f} m^3")
print("A:", reachable(0.60, -0.50, 0.40),
      " B:", reachable(-0.70, -0.10, 0.50))

# Sinov: to'liq aylanishda hajm silindrik qatlam hajmiga teng
full = np.pi * (R_MAX**2 - R_MIN**2) * (Z_MAX - Z_MIN)
assert np.isclose(volume(), full * 300/360)
assert not reachable(0.10, 0.0, 0.5)      # r < r_min
print("barcha sinovlar o'tdi")

def chizma():
    """Ish zonasi: yuqoridan ko'rinish va vertikal kesim."""
    import matplotlib.pyplot as plt
    A, B = (0.60, -0.50, 0.40), (-0.70, -0.10, 0.50)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    f = np.linspace(PHI_MIN, PHI_MAX, 200)
    ax1.fill(np.r_[R_MAX*np.cos(f), R_MIN*np.cos(f[::-1])], np.r_[R_MAX*np.sin(f), R_MIN*np.sin(f[::-1])],
             color="tab:blue", alpha=0.3, label="ish zonasi")
    ax2.fill([R_MIN, R_MAX, R_MAX, R_MIN], [Z_MIN, Z_MIN, Z_MAX, Z_MAX], color="tab:blue", alpha=0.3)
    for name, (x, y, z) in (("A", A), ("B", B)):
        ok = reachable(x, y, z); c = "tab:green" if ok else "red"
        ax1.plot(x, y, "o", color=c, ms=9, label=f"{name}: " + ("yetadi" if ok else "yetmaydi"))
        ax2.plot(np.hypot(x, y), z, "o", color=c, ms=9)
        ax1.annotate(name, (x, y), (6, 6), textcoords="offset points")
        ax2.annotate(name, (np.hypot(x, y), z), (6, 6), textcoords="offset points")
    ax1.plot(0, 0, "ks"); ax1.set_aspect("equal"); ax1.legend(loc="upper right", fontsize=8)
    ax1.set_title("yuqoridan ko'rinish"); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m")
    ax2.set_xlim(0, 1.2); ax2.set_ylim(0, 1.2); ax2.set_aspect("equal")
    ax2.set_title("vertikal kesim"); ax2.set_xlabel("r, m"); ax2.set_ylabel("z, m")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
