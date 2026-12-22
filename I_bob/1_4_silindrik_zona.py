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
