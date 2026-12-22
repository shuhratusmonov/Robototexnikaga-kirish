"""IX bob uchun umumiy funksiyalar: trayektoriyalarni hosil qilish.
Belgilar Lynch va Park «Modern Robotics» kitobiga mos: yo'l theta(s), s in [0, 1],
vaqt masshtabi s(t), trayektoriya theta(s(t))."""
import numpy as np
from scipy.optimize import linprog
from kin import exp6, Tinv, log6
from dyn import lagrange_2r, P2R

# ---------------- vaqt masshtablari (9.2-paragraf) ----------------
def cubic(T, t):
    """(9.8): s = 3u^2 - 2u^3, u = t/T. Qaytaradi s, s', s''."""
    u = np.clip(t / T, 0, 1)
    return 3 * u**2 - 2 * u**3, (6 * u - 6 * u**2) / T, (6 - 12 * u) / T**2

def quintic(T, t):
    """(9.10): s = 10u^3 - 15u^4 + 6u^5. Qaytaradi s, s', s'', s'''."""
    u = np.clip(t / T, 0, 1)
    return (10 * u**3 - 15 * u**4 + 6 * u**5, (30 * u**2 - 60 * u**3 + 30 * u**4) / T,
            (60 * u - 180 * u**2 + 120 * u**3) / T**2, (60 - 360 * u + 360 * u**2) / T**3)

def t_min_poly(d, vmax, amax, kind='quintic'):
    """(9.12): tezlik va tezlanish chegaralari bo'yicha eng kichik T."""
    kv, ka = (1.5, 6.0) if kind == 'cubic' else (1.875, 10 / np.sqrt(3))
    return max(kv * abs(d) / vmax, np.sqrt(ka * abs(d) / amax))

# ---------------- trapetsiya va S-profil (9.3-paragraf) ----------------
def trapezoid(d, v, a, t):
    """(9.13)-(9.15): trapetsiyasimon (yoki uchburchak) tezlik profili. q, v, a."""
    if d < v * v / a:                      # uchburchak profil (9.15)
        v = np.sqrt(d * a)
    ta = v / a; T = d / v + ta
    t = np.clip(t, 0, T)
    if t < ta: return a * t**2 / 2, a * t, a
    if t < T - ta: return v * ta / 2 + v * (t - ta), v, 0.0
    r = T - t; return d - a * r**2 / 2, a * r, -a

def trap_time(d, v, a):
    """(9.14)-(9.15)."""
    return d / v + v / a if d >= v * v / a else 2 * np.sqrt(d / a)

def scurve_time(d, v, a, j):
    """(9.16)-(9.17): 7 bosqichli, jerk cheklangan profil (simmetrik) vaqti.
    Chegaraga yetmagan hollarda v va a mos ravishda kamaytiriladi."""
    if v < a * a / j: a = np.sqrt(v * j)              # tezlanish chegarasiga yetmaydi
    if d >= v * (v / a + a / j): return d / v + v / a + a / j
    # tezlik chegarasiga yetmaydi: v ni ikkiga bo'lish bilan topamiz
    lo, hi = 0.0, v
    for _ in range(60):
        vm = (lo + hi) / 2; am = min(a, np.sqrt(vm * j))
        lo, hi = (vm, hi) if vm * (vm / am + am / j) <= d else (lo, vm)
    am = min(a, np.sqrt(lo * j)); return 2 * (lo / am + am / j)

def scurve(d, v, a, j, n=2001):
    """S-profilni sonli quradi: jerk -> a -> v -> q (Eyler). Qaytaradi t, q, v, a, j."""
    T = scurve_time(d, v, a, j)
    if v < a * a / j: a = np.sqrt(v * j)
    if d < v * (v / a + a / j):                   # v ni qayta topish
        lo, hi = 0.0, v
        for _ in range(60):
            vm = (lo + hi) / 2; am = min(a, np.sqrt(vm * j))
            lo, hi = (vm, hi) if vm * (vm / am + am / j) <= d else (lo, vm)
        v = lo; a = min(a, np.sqrt(v * j))
    tj, ta = a / j, v / a - a / j; tv = T - 2 * (2 * tj + ta)
    edges = np.cumsum([0, tj, ta, tj, tv, tj, ta, tj]); jerk = [j, 0, -j, 0, -j, 0, j]
    t = np.linspace(0, T, n); J = np.zeros(n)
    for k in range(7): J[(t >= edges[k]) & (t < edges[k + 1])] = jerk[k]
    dt = t[1] - t[0]; A = np.cumsum(J) * dt; V = np.cumsum(A) * dt; Q = np.cumsum(V) * dt
    return t, Q, V, A, J

# ---------------- oraliq nuqtalar (9.4-paragraf) ----------------
def via_heuristic(q, t):
    """(9.20): oraliq tezliklar: qo'shni qiyaliklar o'rtachasi, ishora o'zgarsa 0."""
    m = np.diff(q) / np.diff(t); v = np.zeros(len(q))
    for k in range(1, len(q) - 1):
        v[k] = 0.0 if m[k - 1] * m[k] <= 0 else (m[k - 1] + m[k]) / 2
    return v

def via_cubic(q, t, v, tt):
    """(9.18)-(9.19): har bir oraliqda kubik polinom (holat va tezlik berilgan)."""
    k = np.clip(np.searchsorted(t, tt, side='right') - 1, 0, len(t) - 2)
    T = t[k + 1] - t[k]; s = tt - t[k]
    a0, a1 = q[k], v[k]
    a2 = (3 * q[k + 1] - 3 * q[k] - 2 * v[k] * T - v[k + 1] * T) / T**2
    a3 = (2 * q[k] + (v[k] + v[k + 1]) * T - 2 * q[k + 1]) / T**3
    return a0 + a1 * s + a2 * s**2 + a3 * s**3, a1 + 2 * a2 * s + 3 * a3 * s**2, 2 * a2 + 6 * a3 * s

def spline_vel(q, t, v0=0.0, vn=0.0):
    """(9.21): C2 uzluksiz kubik splayn uchun oraliq tezliklar (uch diagonalli tizim)."""
    n = len(q); h = np.diff(t); A = np.zeros((n, n)); b = np.zeros(n)
    A[0, 0] = A[-1, -1] = 1; b[0], b[-1] = v0, vn
    for k in range(1, n - 1):
        A[k, k - 1], A[k, k], A[k, k + 1] = 1 / h[k - 1], 2 / h[k - 1] + 2 / h[k], 1 / h[k]
        b[k] = 3 * (q[k] - q[k - 1]) / h[k - 1]**2 + 3 * (q[k + 1] - q[k]) / h[k]**2
    return np.linalg.solve(A, b)

# ---------------- dekart trayektoriyalari (9.1-paragraf) ----------------
def _exp_log(T, s):
    """exp(log(T) s): log6 -> vint o'qi S va burchak th."""
    V = log6(T); th = np.linalg.norm(V[:3]) or np.linalg.norm(V[3:])
    return exp6(V / th, th * s) if th > 0 else np.eye(4)

def screw_path(Xs, Xe, s):
    """(9.5): X(s) = Xs exp(log(Xs^-1 Xe) s)."""
    return Xs @ _exp_log(Tinv(Xs) @ Xe, s)

def decoupled_path(Xs, Xe, s):
    """(9.6): p(s) to'g'ri chiziq, R(s) = Rs exp(log(Rs^T Re) s)."""
    X = np.eye(4); X[:3, 3] = Xs[:3, 3] + s * (Xe[:3, 3] - Xs[:3, 3])
    Rr = np.eye(4); Rr[:3, :3] = Xs[:3, :3].T @ Xe[:3, :3]
    X[:3, :3] = Xs[:3, :3] @ _exp_log(Rr, s)[:3, :3]
    return X

def fk2r(th, L1=0.5, L2=0.4):
    return np.array([L1 * np.cos(th[0]) + L2 * np.cos(th[0] + th[1]), L1 * np.sin(th[0]) + L2 * np.sin(th[0] + th[1])])

def ik2r(x, y, L1=0.5, L2=0.4, elbow=1):
    """Tekis 2R teskari kinematikasi (6.2-paragraf); elbow=+1 -- tirsak pastda (theta2>0)."""
    c2 = (x * x + y * y - L1 * L1 - L2 * L2) / (2 * L1 * L2); t2 = elbow * np.arccos(np.clip(c2, -1, 1))
    t1 = np.arctan2(y, x) - np.arctan2(L2 * np.sin(t2), L1 + L2 * np.cos(t2))
    return np.array([t1, t2])

# ---------------- vaqt bo'yicha optimal parametrlash (9.5-9.6) ----------------
def p2r(payload=0.0):
    """2R parametrlari (8.1-jadval) zveno uchidagi nuqtaviy yuk bilan."""
    p = dict(P2R); m2 = p['m2'] + payload; r2 = (p['m2'] * p['r2'] + payload * p['L2']) / m2
    p['I2'] = p['I2'] + p['m2'] * (r2 - p['r2'])**2 + payload * (p['L2'] - r2)**2
    p['m2'], p['r2'] = m2, r2; return p

def path_coeffs(th, dth, ddth, p):
    """(9.22)-(9.23): yo'l bo'ylab tau = a(s) s'' + b(s) s'^2 + c(s)."""
    M, _, g = lagrange_2r(th, np.zeros(2), p)
    cq = lagrange_2r(th, dth, p)[1] - lagrange_2r(th, np.zeros(2), p)[1]   # c(theta, theta')
    return M @ dth, M @ ddth + cq, g

def topp_ra(path, tau_max, wmax=None, N=300, payload=0.0):
    """(9.28)-(9.32): erishuvchanlik tahlili asosidagi TOPP (Pham, 2018).
    path(s) -> (theta, theta', theta''). Qaytaradi s, x = s'^2, u = s'', T."""
    p = p2r(payload); s = np.linspace(0, 1, N + 1); ds = s[1] - s[0]
    A, B, C, XV = [], [], [], []
    for sk in s:
        th, d1, d2 = path(sk); a, b, c = path_coeffs(th, d1, d2, p)
        A.append(a); B.append(b); C.append(c)
        XV.append(np.min((wmax / np.maximum(np.abs(d1), 1e-9))**2) if wmax is not None else np.inf)
    A, B, C = map(np.array, (A, B, C)); tm = np.asarray(tau_max, float)
    def cons(k):          # A_ub [u, x] <= b_ub
        G = np.vstack([np.c_[A[k], B[k]], -np.c_[A[k], B[k]]]); h = np.r_[tm - C[k], tm + C[k]]
        return G, h
    # orqaga yurish: boshqariladigan to'plamlar K_k = [0, kmax_k] (9.30)
    kmax = np.zeros(N + 1); kmax[N] = 0.0
    for k in range(N - 1, -1, -1):
        G, h = cons(k)
        Gu = np.vstack([G, [[2 * ds, 1]], [[-2 * ds, -1]]]); hu = np.r_[h, kmax[k + 1], 0.0]
        r = linprog([0, -1], A_ub=Gu, b_ub=hu, bounds=[(None, None), (0, min(XV[k], 1e6))], method='highs')
        if r.status != 0: raise ValueError(f'yo\'l bajarilmaydi: k={k}')
        kmax[k] = r.x[1]
    # oldinga yurish: ochko'z tanlov (9.31)
    x = np.zeros(N + 1); u = np.zeros(N)
    for k in range(N):
        G, h = cons(k)
        Gu = np.vstack([G, [[2 * ds, 0]], [[-2 * ds, 0]]]); hu = np.r_[h - G[:, 1] * x[k], kmax[k + 1] - x[k], x[k]]
        r = linprog([-1], A_ub=Gu[:, :1], b_ub=hu, bounds=[(None, None)], method='highs')
        u[k] = r.x[0]; x[k + 1] = max(x[k] + 2 * ds * u[k], 0.0)
    T = np.sum(2 * ds / (np.sqrt(x[:-1]) + np.sqrt(x[1:])))   # (9.32)
    return s, x, u, T

def timing(s, x):
    """s bo'yicha x = s'^2 profilidan t(s) ni tiklaydi."""
    ds = np.diff(s); dt = 2 * ds / (np.sqrt(x[:-1]) + np.sqrt(x[1:]))
    return np.r_[0, np.cumsum(dt)]

def joint_line(q0, q1):
    """(9.3): bo'g'im fazosidagi to'g'ri chiziq."""
    d = np.asarray(q1, float) - np.asarray(q0, float)
    return lambda s: (q0 + s * d, d, np.zeros_like(d))
