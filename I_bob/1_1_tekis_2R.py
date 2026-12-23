"""Robototexnikaga kirish darsligi, 1.1-paragraf.
To'liq dastur: hisoblash, sinovlar va manipulyator chizmasi (matplotlib ixtiyoriy)."""
import numpy as np

def fk_2r(L1, L2, th1, th2):
    """Tekis 2R manipulyatorning to'g'ri kinematikasi.
    th1, th2 - radianda. Natija: (x, y, phi)."""
    x = L1*np.cos(th1) + L2*np.cos(th1 + th2)
    y = L1*np.sin(th1) + L2*np.sin(th1 + th2)
    return x, y, th1 + th2

L1, L2 = 0.40, 0.30
th1, th2 = np.radians(30), np.radians(45)          # burchaklarni o'zgartirib ko'ring
x, y, phi = fk_2r(L1, L2, th1, th2)
print(f"x = {x:.4f} m, y = {y:.4f} m, phi = {np.degrees(phi):.1f} grad")

# Chegaraviy holatlar bo'yicha sinov
assert np.allclose(fk_2r(L1, L2, 0, 0)[:2], (0.70, 0.0))
assert np.allclose(fk_2r(L1, L2, np.pi/2, 0)[:2], (0.0, 0.70))
assert np.isclose(np.hypot(*fk_2r(L1, L2, 0.3, np.pi)[:2]), 0.10)
print("barcha sinovlar o'tdi")

def chizma(L1, L2, th1, th2):
    """Manipulyatorning holati va ish zonasi chegaralari (punktir aylanalar)."""
    import matplotlib.pyplot as plt
    x1, y1 = L1*np.cos(th1), L1*np.sin(th1)          # 2-bo'g'im markazi
    x, y, phi = fk_2r(L1, L2, th1, th2)
    fig, ax = plt.subplots(figsize=(6, 6))
    t = np.linspace(0, 2*np.pi, 300)
    for r in (L1 + L2, abs(L1 - L2)):
        ax.plot(r*np.cos(t), r*np.sin(t), "--", color="gray", lw=1)
    ax.plot([0, x1], [0, y1], lw=6, color="tab:blue", label="1-zveno")
    ax.plot([x1, x], [y1, y], lw=6, color="tab:orange", label="2-zveno")
    ax.plot([0, x1], [0, y1], "o", color="black", ms=10)
    ax.plot(x, y, "o", color="red", ms=10, label="robot uchi")
    ax.set_title(f"x = {x:.4f} m, y = {y:.4f} m, phi = {np.degrees(phi):.1f} grad")
    ax.set_xlabel("x, m"); ax.set_ylabel("y, m")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(loc="lower left")
    plt.show()

try:
    chizma(L1, L2, th1, th2)
except ImportError:
    print("chizma uchun matplotlib kerak: pip install matplotlib")
