"""Robototexnikaga kirish darsligi, 1.1-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def fk_2r(L1, L2, th1, th2):
    """Tekis 2R manipulyatorning to'g'ri kinematikasi.
    th1, th2 - radianda. Natija: (x, y, phi)."""
    x = L1*np.cos(th1) + L2*np.cos(th1 + th2)
    y = L1*np.sin(th1) + L2*np.sin(th1 + th2)
    return x, y, th1 + th2

L1, L2 = 0.40, 0.30
x, y, phi = fk_2r(L1, L2, np.radians(30), np.radians(45))
print(f"x = {x:.4f} m, y = {y:.4f} m, phi = {np.degrees(phi):.1f} grad")

# Chegaraviy holatlar bo'yicha sinov
assert np.allclose(fk_2r(L1, L2, 0, 0)[:2], (0.70, 0.0))
assert np.allclose(fk_2r(L1, L2, np.pi/2, 0)[:2], (0.0, 0.70))
assert np.isclose(np.hypot(*fk_2r(L1, L2, 0.3, np.pi)[:2]), 0.10)
print("barcha sinovlar o'tdi")
