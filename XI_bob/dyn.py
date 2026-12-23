"""VIII bob uchun umumiy funksiyalar: ochiq zanjirlar dinamikasi.
Belgilar Lynch va Park «Modern Robotics» kitobiga mos: Mlist -- massa markazlari
koordinata tizimlari orasidagi uy holatidagi o'tishlar, Glist -- 6x6 fazoviy
inersiya matritsalari, Slist -- fazoviy vint o'qlari."""
import numpy as np
from kin import skew, exp6, Ad, Tinv

def ad(V):
    """[ad_V] -- tezlik vintining Li qavsi matritsasi (8.20)."""
    w, v = skew(V[:3]), skew(V[3:])
    A = np.zeros((6, 6)); A[:3, :3] = w; A[3:, :3] = v; A[3:, 3:] = w
    return A

def G_body(m, I):
    """Fazoviy inersiya matritsasi G_b = diag(I_b, m E) (8.18)."""
    G = np.zeros((6, 6)); G[:3, :3] = I; G[3:, 3:] = m * np.eye(3)
    return G

def steiner(I, m, p):
    """Shteyner teoremasi (8.15): inersiya tenzorini p ga ko'chirish."""
    p = np.asarray(p, float)
    return I + m * (p @ p * np.eye(3) - np.outer(p, p))

def rnea(th, dth, ddth, g, Ftip, Mlist, Glist, Slist):
    """Nyuton--Eyler rekursiv algoritmi (8.23)--(8.28): bo'g'im momentlari."""
    n = len(th); Mi = np.eye(4)
    A = np.zeros((6, n)); AdT = [None] * (n + 1)
    V = np.zeros((6, n + 1)); dV = np.zeros((6, n + 1)); dV[3:, 0] = -np.asarray(g, float)
    for i in range(n):                                   # oldinga yurish: tezliklar
        Mi = Mi @ Mlist[i]
        A[:, i] = Ad(Tinv(Mi)) @ Slist[i]
        Ti = exp6(-A[:, i], th[i]) @ Tinv(Mlist[i])
        AdT[i] = Ad(Ti)
        V[:, i + 1] = AdT[i] @ V[:, i] + A[:, i] * dth[i]
        dV[:, i + 1] = AdT[i] @ dV[:, i] + A[:, i] * ddth[i] + ad(V[:, i + 1]) @ A[:, i] * dth[i]
    AdT[n] = Ad(Tinv(Mlist[n]))
    F = np.asarray(Ftip, float).copy(); tau = np.zeros(n)
    for i in range(n - 1, -1, -1):                       # orqaga yurish: kuchlar
        F = AdT[i + 1].T @ F + Glist[i] @ dV[:, i + 1] - ad(V[:, i + 1]).T @ (Glist[i] @ V[:, i + 1])
        tau[i] = F @ A[:, i]
    return tau

def mass_matrix(th, Mlist, Glist, Slist):
    """M(theta): RNEA ni g = 0, dth = 0, ddth = e_i bilan n marta chaqirish (8.30)."""
    n = len(th); M = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n); e[i] = 1
        M[:, i] = rnea(th, np.zeros(n), e, np.zeros(3), np.zeros(6), Mlist, Glist, Slist)
    return M

def vel_quad(th, dth, Mlist, Glist, Slist):
    """c(theta, dtheta): Koriolis va markazdan qochma hadlar."""
    n = len(th)
    return rnea(th, dth, np.zeros(n), np.zeros(3), np.zeros(6), Mlist, Glist, Slist)

def grav(th, g, Mlist, Glist, Slist):
    """g(theta): gravitatsion hadlar."""
    n = len(th)
    return rnea(th, np.zeros(n), np.zeros(n), g, np.zeros(6), Mlist, Glist, Slist)

def fwd_dyn(th, dth, tau, g, Ftip, Mlist, Glist, Slist):
    """To'g'ri dinamika (8.31): ddth = M^-1 (tau - h)."""
    n = len(th)
    h = rnea(th, dth, np.zeros(n), g, Ftip, Mlist, Glist, Slist)
    return np.linalg.solve(mass_matrix(th, Mlist, Glist, Slist), np.asarray(tau, float) - h)

def rk4_step(f, x, u, dt):
    """Runge--Kutta 4-tartibli bir qadam (8.34): x' = f(x, u)."""
    k1 = f(x, u); k2 = f(x + dt / 2 * k1, u); k3 = f(x + dt / 2 * k2, u); k4 = f(x + dt * k3, u)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

# ---------------- tekis 2R manipulyator (8.1-paragraf) ----------------
P2R = dict(m1=8.0, m2=5.0, L1=0.5, L2=0.4, r1=0.25, r2=0.20, I1=8.0 * 0.5**2 / 12, I2=5.0 * 0.4**2 / 12, g=9.81)

def lagrange_2r(th, dth, p=P2R):
    """Yopiq ko'rinishdagi M, c, g (8.8)--(8.10); theta gorizontaldan, og'irlik -y."""
    m1, m2, L1, r1, r2, I1, I2, g = (p[k] for k in ('m1', 'm2', 'L1', 'r1', 'r2', 'I1', 'I2', 'g'))
    c2, s2 = np.cos(th[1]), np.sin(th[1])
    M = np.array([[m1 * r1**2 + I1 + m2 * (L1**2 + r2**2 + 2 * L1 * r2 * c2) + I2, m2 * (r2**2 + L1 * r2 * c2) + I2],
                  [m2 * (r2**2 + L1 * r2 * c2) + I2, m2 * r2**2 + I2]])
    h = m2 * L1 * r2 * s2
    c = np.array([-h * (2 * dth[0] * dth[1] + dth[1]**2), h * dth[0]**2])
    gv = np.array([(m1 * r1 + m2 * L1) * g * np.cos(th[0]) + m2 * r2 * g * np.cos(th[0] + th[1]),
                   m2 * r2 * g * np.cos(th[0] + th[1])])
    return M, c, gv

def model_2r(p=P2R, payload=0.0):
    """2R ni RNEA uchun Mlist, Glist, Slist ko'rinishida (z o'qi tekislikka tik).
    payload -- zveno uchidagi nuqtaviy yuk, kg (2-zvenoga qo'shiladi)."""
    m1, m2, L1, L2, r1, r2, I1, I2 = (p[k] for k in ('m1', 'm2', 'L1', 'L2', 'r1', 'r2', 'I1', 'I2'))
    m2t = m2 + payload; r2t = (m2 * r2 + payload * L2) / m2t        # yuk bilan massa markazi
    I2t = I2 + m2 * (r2t - r2)**2 + payload * (L2 - r2t)**2         # Shteyner
    T = lambda x: np.array([[1, 0, 0, x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    Mlist = [T(r1), T(L1 - r1 + r2t), T(L2 - r2t)]
    Glist = [G_body(m1, np.diag([0, I1, I1])), G_body(m2t, np.diag([0, I2t, I2t]))]
    Slist = [np.array([0, 0, 1, 0, 0, 0.0]), np.array([0, 0, 1, 0, -L1, 0.0])]
    return Mlist, Glist, Slist

G0 = np.array([0, -9.81, 0])                                         # og'irlik kuchi tezlanishi, m/s^2

def quintic(T, t):
    """Beshinchi darajali vaqt masshtabi s(t), s', s'' (IX bobda batafsil)."""
    u = np.clip(t / T, 0, 1)
    return 10 * u**3 - 15 * u**4 + 6 * u**5, (30 * u**2 - 60 * u**3 + 30 * u**4) / T, (60 * u - 180 * u**2 + 120 * u**3) / T**2
