"""Robototexnikaga kirish darsligi, 2.4-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def pan_rate(omega_e, lam_deg):
    """Burilish o'qi tezligi (2.5)."""
    return omega_e / np.cos(np.radians(lam_deg))

for lam in (0, 60, 89, 89.9):
    print(f"lambda = {lam:5.1f} grad: psi_dot = {pan_rate(0.5, lam):7.1f} rad/s")
lam_max = np.degrees(np.arccos(0.5 / 3.0))
print(f"kuzatish chegarasi: lambda <= {lam_max:.1f} grad")

# Sinov: (2.4) bo'yicha olingan nuqta (2.6) cheklovni qanoatlantiradi
lam, psi = np.radians(37.0), np.radians(-112.0)
p = np.array([np.cos(lam)*np.cos(psi), np.cos(lam)*np.sin(psi), np.sin(lam)])
assert np.isclose(p @ p, 1.0)
assert np.isclose(pan_rate(0.5, lam_max), 3.0)
print("barcha sinovlar o'tdi")
