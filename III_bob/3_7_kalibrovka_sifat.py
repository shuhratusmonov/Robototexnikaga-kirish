"""3.7-paragraf. TCP kalibrovkasi (3.30), ISO 9283 AP/RP (3.31)-(3.32), Cp/Cpk (3.33), o'lchamlar zanjiri (3.34)."""
import numpy as np
def rot(axis, a):
    axis = np.array(axis, float) / np.linalg.norm(axis); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def tcp_calib(Rs, ps):                                           # (3.30)
    A = np.vstack([np.hstack([R, -np.eye(3)]) for R in Rs]); b = np.hstack([-p for p in ps])
    x, *_ = np.linalg.lstsq(A, b, rcond=None); res = A @ x - b
    return x[:3], x[3:], np.sqrt(np.mean(res.reshape(-1, 3) ** 2 * 3, axis=0).sum() / 3)
def iso9283(P, Pc):                                              # (3.31)-(3.32)
    m = P.mean(0); AP = np.linalg.norm(m - Pc); l = np.linalg.norm(P - m, axis=1)
    return AP, l.mean() + 3 * l.std(ddof=1)
def cpk(x, lsl, usl):                                            # (3.33)
    mu, s = x.mean(), x.std(ddof=1); return (usl - lsl) / (6 * s), min(usl - mu, mu - lsl) / (3 * s)
if __name__ == '__main__':
    t_true = np.array([0.012, -0.004, 0.185]); pc = np.array([0.60, 0.10, 0.25])   # m
    rng = np.random.default_rng(3); Rs, ps = [], []
    for ax, a in (((1, 0, 0), 0.0), ((1, 0, 0), 0.5), ((0, 1, 0), 0.5), ((1, 1, 0), -0.6)):
        R = rot(ax, a) @ rot((1, 0, 0), np.pi); Rs.append(R)
        ps.append(pc - R @ t_true + rng.normal(0, 0.0002, 3))   # o'lchov shovqini 0,2 mm
    t, p, _ = tcp_calib(Rs, ps)
    print('TCP, mm:', (1000 * t).round(2), ' nuqta, mm:', (1000 * p).round(2), ' xato, mm:', round(1000 * np.linalg.norm(t - t_true), 3))
    assert np.linalg.norm(t - t_true) < 0.001
    Pc = np.array([800.0, 0.0, 600.0]); P = Pc + np.array([0.35, -0.12, 0.20]) + rng.normal(0, 0.012, (30, 3))  # mm
    AP, RP = iso9283(P, Pc); print('AP = %.3f mm, RP = %.3f mm' % (AP, RP))
    x = rng.normal(0.08, 0.11, 125); Cp, Cpk = cpk(x, -0.5, 0.5); print('Cp = %.2f, Cpk = %.2f' % (Cp, Cpk))
    T = np.array([0.05, 0.10, 0.02, 0.15, 0.08])                # o'lchamlar zanjiri, +- mm
    print('eng yomon holat %.3f, RSS %.3f mm' % (T.sum(), np.sqrt((T ** 2).sum())))   # (3.34)
    print('barcha sinovlar o\'tdi')
