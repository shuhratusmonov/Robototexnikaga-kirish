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
