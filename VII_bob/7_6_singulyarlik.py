"""7.6-paragraf. (7.26)-(7.28): singulyarliklar, shartlanganlik soni, GCI."""
import numpy as np
from parallel import *
TMIN, TMAX = np.radians(-20), np.radians(85)
if __name__ == '__main__':
    ph = np.radians(np.arange(-180, 181, 1.0))
    d = np.array([np.linalg.det(rpr_Jinv([0.4, 0.3, f])) for f in ph])
    print('3xRPR II tur singulyarlik, grad:', np.degrees(ph[np.where(np.diff(np.sign(d)))[0]]))
    xs = [0.40, 0.30, np.radians(120)]; assert abs(np.linalg.det(rpr_Jinv(xs))) < 1e-12
    for yaw in (0, 30, 60, 80, 90):
        J = sg_Jinv(np.array([0, 0, H0]), rotz(np.radians(yaw)))
        print(f'yaw={yaw:2d}  det={np.linalg.det(J):.5f}  kappa={np.linalg.cond(J):.3g}')
    g = np.linspace(-0.65, 0.65, 66); inv = []
    for xx in g:
        for yy in g:
            try: t = delta_ik([xx, yy, -0.8])
            except ValueError: continue
            if np.all(t >= TMIN) and np.all(t <= TMAX): inv.append(1 / np.linalg.cond(delta_J(np.array([xx, yy, -0.8]))[0]))
    gci = np.mean(inv); print(f'Delta, z=-0.80 m kesimi: GCI ~ {gci:.3f}, nuqtalar {len(inv)}')
    assert 0 < gci <= 1
    print('barcha sinovlar o\'tdi')

def chizma():
    """Teskari Yakobian determinanti: nol nuqtalar singulyarlikdir."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5)); ax.plot(np.degrees(ph), d); ax.axhline(0, color="black", lw=1)
    k = np.where(np.diff(np.sign(d)))[0]; ax.plot(np.degrees(ph[k]), 0 * k, "ro", label="singulyarlik")
    ax.set_xlabel("platforma burchagi phi, grad"); ax.set_ylabel("det J_inv"); ax.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
