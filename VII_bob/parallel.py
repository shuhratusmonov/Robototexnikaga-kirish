"""VII bob. Parallel mexanizmlar kinematikasi uchun umumiy funksiyalar.
3xRPR tekis mexanizm, Styuart-Goff platformasi va Delta roboti."""
import numpy as np
from kin import skew, log3

def rot2(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[c, -s], [s, c]])

def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

def expso3(w):
    th = np.linalg.norm(w)
    if th < 1e-14: return np.eye(3)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K

# ----------------------------- 3xRPR (7.2) -----------------------------
A3 = np.array([[0.0, 0.0], [0.80, 0.0], [0.40, 0.70]])          # asos sharnirlari, m
s3 = 0.30                                                       # platforma tomoni, m
B3 = s3 / np.sqrt(3) * np.array([[np.cos(a), np.sin(a)] for a in np.radians([270, 30, 150])])

def rpr_ik(x, A=A3, B=B3):
    """(7.6): platforma holati x=(px, py, phi) -> tayanch uzunliklari rho."""
    p, R = np.array(x[:2]), rot2(x[2])
    return np.array([np.linalg.norm(p + R @ B[i] - A[i]) for i in range(3)])

def rpr_Jinv(x, A=A3, B=B3):
    """(7.19): rho_dot = J_inv x_dot (x_dot = (px', py', phi'))."""
    p, R = np.array(x[:2]), rot2(x[2]); J = np.zeros((3, 3))
    for i in range(3):
        b = R @ B[i]; u = p + b - A[i]; u = u / np.linalg.norm(u)
        J[i] = [u[0], u[1], b[0] * u[1] - b[1] * u[0]]
    return J

def rpr_fk(rho, x0, A=A3, B=B3, tol=1e-12, kmax=40, hist=None):
    """(7.8): Nyuton-Rafson usuli bilan to'g'ri kinematika."""
    x = np.array(x0, float)
    for k in range(kmax):
        r = rpr_ik(x, A, B) - rho
        if hist is not None: hist.append((x.copy(), np.linalg.norm(r)))
        if np.linalg.norm(r) < tol: return x
        x = x - np.linalg.solve(rpr_Jinv(x, A, B), r)
    raise RuntimeError('yaqinlashmadi')

def rpr_all_fk(rho, n=4000, seed=1, A=A3, B=B3):
    """Ko'p boshlang'ich nuqtadan barcha haqiqiy yechimlarni yig'ish (6 tagacha)."""
    rng = np.random.default_rng(seed); sols = []
    for _ in range(n):
        x0 = [rng.uniform(-0.6, 1.4), rng.uniform(-0.8, 1.4), rng.uniform(-np.pi, np.pi)]
        try: x = rpr_fk(rho, x0, A, B, kmax=60)
        except (RuntimeError, np.linalg.LinAlgError): continue
        x[2] = (x[2] + np.pi) % (2 * np.pi) - np.pi
        if not any(np.allclose(x, s, atol=1e-6) for s in sols): sols.append(x)
    return sorted(sols, key=lambda s: s[2])

# ------------------------ Styuart-Goff platformasi (7.3) ------------------------
RB, RP, H0 = 0.50, 0.25, 0.60            # asos va platforma radiuslari, uy balandligi, m
_ab = np.radians([0 - 15, 0 + 15, 120 - 15, 120 + 15, 240 - 15, 240 + 15])
_ap = np.radians([-60 + 15, 60 - 15, 60 + 15, 180 - 15, 180 + 15, 300 - 15])
AS = np.array([[RB * np.cos(a), RB * np.sin(a), 0.0] for a in _ab])
BS = np.array([[RP * np.cos(a), RP * np.sin(a), 0.0] for a in _ap])

def rpy(r, p, y):
    """Z-Y-X (yaw-pitch-roll) burchaklaridan aylanish matritsasi."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return rotz(y) @ Ry @ Rx

def sg_ik(p, R, A=AS, B=BS):
    """(7.10): rho_i = || p + R b_i - a_i ||."""
    L = p + (R @ B.T).T - A
    return np.linalg.norm(L, axis=1)

def sg_Jinv(p, R, A=AS, B=BS):
    """(7.20): rho_dot = J_inv [omega; v]."""
    J = np.zeros((6, 6))
    for i in range(6):
        b = R @ B[i]; u = p + b - A[i]; u = u / np.linalg.norm(u)
        J[i, :3] = np.cross(b, u); J[i, 3:] = u
    return J

def sg_fk(rho, p0, R0, A=AS, B=BS, tol=1e-12, kmax=40, hist=None):
    """(7.12)-(7.13): to'g'ri kinematika, Nyuton-Rafson, SE(3) da yangilash."""
    p, R = np.array(p0, float), np.array(R0, float)
    for k in range(kmax):
        r = sg_ik(p, R, A, B) - rho
        if hist is not None: hist.append(np.linalg.norm(r))
        if np.linalg.norm(r) < tol: return p, R
        d = -np.linalg.solve(sg_Jinv(p, R, A, B), r)
        R = expso3(d[:3]) @ R; p = p + d[3:]
    raise RuntimeError('yaqinlashmadi')

# ------------------------------- Delta (7.4) -------------------------------
RD, rD, LA, LB = 0.20, 0.05, 0.35, 0.80   # asos, platforma radiuslari; yelka, bilak uzunligi, m
PHI = np.radians([0, 120, 240])

def delta_ik(P, R=RD, r=rD, la=LA, lb=LB):
    """(7.15)-(7.16): platforma markazi P -> uch yelka burchagi (pastga musbat)."""
    th = []
    for ph in PHI:
        c, s = np.cos(ph), np.sin(ph)
        x = c * P[0] + s * P[1] + r - R          # yelka tekisligidagi koordinata
        y = -s * P[0] + c * P[1]                 # tekislikka tik
        z = P[2]
        # 2*la*(x cos t - z sin t)... : a cos t + b sin t = e
        a, b = 2 * la * x, -2 * la * z
        e = x * x + y * y + z * z + la * la - lb * lb
        den = np.hypot(a, b)
        if abs(e) > den: raise ValueError('nuqta ishchi fazodan tashqarida')
        g = np.arctan2(b, a)
        t = g - np.arccos(e / den)               # tirsak tashqarida bo'lgan yechim
        th.append(t)
    return np.array(th)

def delta_elbows(th, R=RD, r=rD, la=LA):
    """Tirsak nuqtalarini platforma markazi tomon r ga siljitilgan holda qaytaradi."""
    E = []
    for ph, t in zip(PHI, th):
        c, s = np.cos(ph), np.sin(ph)
        rad = R - r + la * np.cos(t)
        E.append([c * rad, s * rad, -la * np.sin(t)])
    return np.array(E)

def delta_fk(th, R=RD, r=rD, la=LA, lb=LB):
    """(7.17): uch sferaning kesishishi (pastki yechim)."""
    E = delta_elbows(th, R, r, la)
    p1, p2, p3 = E
    ex = (p2 - p1) / np.linalg.norm(p2 - p1)
    i = ex @ (p3 - p1)
    ey = p3 - p1 - i * ex; ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    d = np.linalg.norm(p2 - p1); j = ey @ (p3 - p1)
    x = d / 2
    y = (i * i + j * j - 2 * i * x) / (2 * j)
    z2 = lb * lb - x * x - y * y
    if z2 < 0: raise ValueError('sferalar kesishmaydi')
    sols = [p1 + x * ex + y * ey + sgn * np.sqrt(z2) * ez for sgn in (1, -1)]
    return min(sols, key=lambda q: q[2])

def delta_J(P, R=RD, r=rD, la=LA, lb=LB):
    """(7.22): A P_dot = B th_dot, J = A^{-1} B (P_dot = J th_dot)."""
    th = delta_ik(P, R, r, la, lb); E = delta_elbows(th, R, r, la)
    A = np.zeros((3, 3)); Bm = np.zeros((3, 3))
    for k, (ph, t) in enumerate(zip(PHI, th)):
        c, s = np.cos(ph), np.sin(ph)
        f = P - E[k]                                   # bilak vektori
        dE = la * np.array([-c * np.sin(t), -s * np.sin(t), -np.cos(t)])
        A[k] = f; Bm[k, k] = f @ dE
    return np.linalg.solve(A, Bm), A, Bm
