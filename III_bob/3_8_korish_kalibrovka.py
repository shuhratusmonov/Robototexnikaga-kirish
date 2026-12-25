"""3.8-paragraf. Kamera modeli (3.35), kamera-robot kalibrovkasi Kabsch usuli (3.36)-(3.37), nazorat iqtisodi (3.38)."""
import numpy as np
def proj(P, f=1200.0, cx=640.0, cy=480.0):                       # (3.35) piksel
    return np.c_[f * P[:, 0] / P[:, 2] + cx, f * P[:, 1] / P[:, 2] + cy]
def kabsch(A, B):                                                # (3.36)-(3.37): B ~ R A + p
    ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(H); d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T; return R, cb - R @ ca
def rotz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
if __name__ == '__main__':
    rng = np.random.default_rng(7)
    Rt = rotz(np.radians(32)) @ np.diag([1, -1, -1]); pt = np.array([0.55, -0.10, 0.90])
    Pc = np.c_[rng.uniform(-0.15, 0.15, (8, 2)), rng.uniform(0.85, 0.95, 8)]     # kamera tizimida, m
    Pr = (Rt @ Pc.T).T + pt + rng.normal(0, 0.0003, (8, 3))                       # robot tizimida, 0,3 mm shovqin
    R, p = kabsch(Pc, Pr); err = np.linalg.norm((R @ Pc.T).T + p - Pr, axis=1)
    ang = np.degrees(np.arccos((np.trace(R.T @ Rt) - 1) / 2))
    print('qoldiq RMS %.3f mm, burchak xatosi %.3f grad, holat xatosi %.3f mm' % (1000 * np.sqrt((err**2).mean()), ang, 1000 * np.linalg.norm(p - pt)))
    print('piksel:', proj(Pc[:2]).round(1))
    N, q, Cfa, Cfr = 1e6, 0.004, 40.0, 0.8                       # (3.38)
    for nom, fa, fr in (('qattiq chegara', 0.02, 0.030), ("yumshoq chegara", 0.10, 0.008)):
        C = N * (q * fa * Cfa + (1 - q) * fr * Cfr); print(f'{nom}: yillik xarajat {C:.0f} $')
    assert np.allclose(R, Rt, atol=5e-3)
    print('barcha sinovlar o\'tdi')

def chizma():
    """Nishonlarning tasviri, kalibrlash qoldig'i va nazorat xarajati."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.5)); u = proj(Pc); k = np.arange(1, 9)
    ax1.plot(u[:, 0], u[:, 1], "o", ms=9); ax1.plot(640, 480, "r+", ms=14)
    for i, uv in zip(k, u): ax1.annotate(str(i), uv, (6, 6), textcoords="offset points")
    ax1.set_xlim(0, 1280); ax1.set_ylim(960, 0); ax1.set_aspect("equal"); ax1.set_xlabel("u, piksel"); ax1.set_ylabel("v, piksel"); ax1.set_title("8 nishon kamera tasvirida")
    ax2.bar(k, 1000*err); ax2.axhline(1000*np.sqrt((err**2).mean()), color="tab:red", ls="--", label="RMS"); ax2.set_xlabel("nishon raqami"); ax2.set_ylabel("qoldiq xato, mm"); ax2.set_title("kalibrlashdan keyin"); ax2.legend()
    nomlar = ["qattiq", "yumshoq"]; otgan = [N*q*f*Cfa/1000 for f in (0.02, 0.10)]; rad = [N*(1 - q)*f*Cfr/1000 for f in (0.030, 0.008)]
    ax3.bar(nomlar, otgan, color="tab:red", label="o'tib ketgan nuqson"); ax3.bar(nomlar, rad, bottom=otgan, color="tab:orange", label="bekor rad etilgan")
    for i in (0, 1): ax3.text(i, otgan[i] + rad[i], f"{otgan[i] + rad[i]:.1f}", ha="center", va="bottom")
    ax3.set_ylim(0, 1.25*max(a + b for a, b in zip(otgan, rad))); ax3.set_ylabel("yillik xarajat, ming $"); ax3.set_title("nazorat chegarasi"); ax3.legend(fontsize=8)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
