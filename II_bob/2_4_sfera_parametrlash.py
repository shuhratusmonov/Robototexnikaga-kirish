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

def chizma():
    """Qutbga yaqinlashganda burilish o'qi tezligining o'sishi."""
    import matplotlib.pyplot as plt
    lam = np.linspace(0, 89, 500)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(lam, pan_rate(0.5, lam), label="kerakli tezlik")
    ax.axhline(3.0, color="tab:red", ls="--", label="yuritma chegarasi 3 rad/s")
    ax.plot(lam_max, 3.0, "ro"); ax.annotate(f"{lam_max:.1f} grad", (lam_max, 3.0), (-60, 8), textcoords="offset points")
    ax.set_ylim(0, 12); ax.set_xlabel("lambda, grad"); ax.set_ylabel("psi_dot, rad/s"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
