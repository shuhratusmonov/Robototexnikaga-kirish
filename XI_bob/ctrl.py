"""XI bob. Robotni boshqarish: xatolik dinamikasi, tezlik va moment kirishli boshqaruv,
hisoblangan momentlar usuli, vazifalar fazosida boshqarish, kuch, impedans va admittans boshqaruvi.
2R misollar VIII bobdagi model (dyn.py, 8.1-jadval) bilan bajariladi."""
import numpy as np
from dyn import lagrange_2r, P2R
from traj import quintic, p2r

# ---------------- xatolik dinamikasi (11.1) ----------------
def second_order(wn, zeta):
    """(11.3)-(11.6): ikkinchi tartibli xatolik dinamikasi ko'rsatkichlari.
    Qaytaradi: o'ta rostlanish (%), 2 % li rostlanish vaqti (s) taxminiy formulasi."""
    Mp = 100 * np.exp(-np.pi * zeta / np.sqrt(1 - zeta**2)) if zeta < 1 else 0.0
    return Mp, 4 / (zeta * wn)

def step_metrics(t, e, e0):
    """Simulyatsiya natijasidan: o'ta rostlanish (%) va |e| <= 2 % |e0| bo'lgan rostlanish vaqti."""
    Mp = max(0.0, -np.min(e / e0)) * 100
    out = np.where(np.abs(e) > 0.02 * abs(e0))[0]
    ts = t[out[-1] + 1] if len(out) and out[-1] + 1 < len(t) else (t[0] if not len(out) else np.inf)
    return Mp, ts

def sim_error(Kp, Kd, e0=1.0, T=2.0, dt=1e-4):
    """e'' + Kd e' + Kp e = 0 ni sonli yechish (11.2)."""
    n = int(T / dt); e, de = e0, 0.0; E = np.empty(n)
    for k in range(n):
        dde = -Kd * de - Kp * e; de += dde * dt; e += de * dt; E[k] = e
    return np.arange(1, n + 1) * dt, E

# ---------------- bir bo'g'imli robot (11.2-11.3) ----------------
J1, B1, MGR = 0.5, 0.2, 2.0           # kg m^2, N m s/rad, N m (m g r)

def joint_dyn(th, dth, tau, tau_d=0.0):
    """(11.10): J th'' + b th' + m g r cos th = tau + tau_d."""
    return (tau + tau_d - B1 * dth - MGR * np.cos(th)) / J1

def sim_joint(ctrl, thd_fun, T=3.0, dt=1e-3, th0=0.0, tau_d=0.0):
    """Moment kirishli bo'g'imni RK4 bilan modellashtirish; ctrl(t, th, dth, ei) -> tau."""
    n = int(T / dt); x = np.array([th0, 0.0]); ei = 0.0; out = np.zeros((n, 3))
    for k in range(n):
        t = k * dt; thd = thd_fun(t)[0]; e = thd - x[0]
        tau = ctrl(t, x[0], x[1], ei)
        f = lambda x_: np.array([x_[1], joint_dyn(x_[0], x_[1], tau, tau_d)])
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); ei += e * dt
        out[k] = (t + dt, x[0], thd_fun(t + dt)[0] - x[0])
    return out

def sim_velocity(law, thd_fun, T=4.0, dt=1e-3, drift=0.05):
    """(11.7)-(11.9): tezlik kirishli bo'g'im th' = u + drift (yuritma ofseti, rad/s)."""
    n = int(T / dt); th = 0.0; ei = 0.0; E = np.zeros(n)
    for k in range(n):
        t = k * dt; thd, dthd = thd_fun(t); e = thd - th
        u = law(e, ei, dthd); th += (u + drift) * dt; ei += e * dt
        E[k] = thd_fun(t + dt)[0] - th
    return np.arange(1, n + 1) * dt, E

# ---------------- ko'p bo'g'imli 2R robot (11.4-11.5) ----------------
QA, QB = np.radians([-30.0, 60.0]), np.radians([60.0, -30.0])

def ref_2r(t, T=1.0):
    """Beshinchi darajali vaqt masshtabi bo'yicha QA -> QB (IX bob), keyin to'xtash."""
    s, sd, sdd = quintic(T, t)[:3] if t < T else (1.0, 0.0, 0.0)
    d = QB - QA; return QA + s * d, sd * d, sdd * d

def scaled(p, k):
    """Modeldagi massa va inertsiyalarni k marta noto'g'ri baholash (model xatosi)."""
    q = dict(p)
    for key in ('m1', 'm2', 'I1', 'I2'): q[key] = p[key] * k
    return q

def sim_2r(controller, T=1.6, dt=1e-3, payload=0.0, ref=ref_2r, tau_max=None):
    """2R robotni RK4 bilan modellashtirish. controller(t, th, dth, thd, dthd, ddthd, ei) -> tau."""
    p = p2r(payload); n = int(T / dt); th, dth = QA.copy(), np.zeros(2); ei = np.zeros(2)
    log = np.zeros((n, 6))
    def f(x, tau):
        M, c, g = lagrange_2r(x[:2], x[2:], p); return np.r_[x[2:], np.linalg.solve(M, tau - c - g)]
    for k in range(n):
        t = k * dt; thd, dthd, ddthd = ref(t)
        tau = controller(t, th, dth, thd, dthd, ddthd, ei)
        if tau_max is not None: tau = np.clip(tau, -tau_max, tau_max)
        x = np.r_[th, dth]
        k1 = f(x, tau); k2 = f(x + dt / 2 * k1, tau); k3 = f(x + dt / 2 * k2, tau); k4 = f(x + dt * k3, tau)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); th, dth = x[:2], x[2:]
        ei += (thd - th) * dt
        e = ref(t + dt)[0] - th; log[k] = (t + dt, *e, *tau, np.linalg.norm(e))
    return log

def pid_gains(wn=20.0, Jd=np.array([1.2, 0.25])):
    """Har bir bo'g'im uchun (s + wn)^3 qutblar bo'yicha PID koeffitsiyentlari (11.12), (11.14)."""
    return 3 * Jd * wn**2, Jd * wn**3, 3 * Jd * wn

def ctrl_pid(wn=20.0, Jd=np.array([1.2, 0.25])):
    """(11.14): markazlashmagan PID (model ishlatilmaydi)."""
    Kp, Ki, Kd = pid_gains(wn, Jd)
    return lambda t, th, dth, thd, dthd, ddthd, ei: Kp * (thd - th) + Ki * ei + Kd * (dthd - dth)

def ctrl_pdg(Kp=np.array([480.0, 100.0]), Kd=np.array([72.0, 15.0]), p_model=P2R):
    """(11.15): PD + gravitatsiyani kompensatsiyalash."""
    def c(t, th, dth, thd, dthd, ddthd, ei):
        g = lagrange_2r(th, np.zeros(2), p_model)[2]
        return Kp * (thd - th) + Kd * (dthd - dth) + g
    return c

def ctrl_ct(wn=20.0, zeta=1.0, p_model=P2R, Ki=0.0):
    """(11.17): hisoblangan momentlar usuli: tau = M^(th_d'' + Kd e' + Kp e + Ki int e) + c^ + g^."""
    Kp, Kd = wn**2, 2 * zeta * wn
    def c(t, th, dth, thd, dthd, ddthd, ei):
        M, cv, g = lagrange_2r(th, dth, p_model)
        a = ddthd + Kd * (dthd - dth) + Kp * (thd - th) + Ki * ei
        return M @ a + cv + g
    return c

def metrics_2r(log, T_move=1.0):
    """Eng katta kuzatish xatosi (gradus) va harakat tugagach 0,3 s dagi xato (gradus)."""
    t = log[:, 0]; en = np.degrees(log[:, 5]); k = np.searchsorted(t, T_move + 0.3)
    return en.max(), en[k], np.abs(log[:, 3:5]).max(0)

# ---------------- vazifalar fazosida boshqarish (11.5) ----------------
def fk(th, L1=0.5, L2=0.4):
    return np.array([L1 * np.cos(th[0]) + L2 * np.cos(th[0] + th[1]), L1 * np.sin(th[0]) + L2 * np.sin(th[0] + th[1])])

def jac(th, L1=0.5, L2=0.4):
    s1, c1 = np.sin(th[0]), np.cos(th[0]); s12, c12 = np.sin(th.sum()), np.cos(th.sum())
    return np.array([[-L1 * s1 - L2 * s12, -L2 * s12], [L1 * c1 + L2 * c12, L2 * c12]])

def jdot_qdot(th, dth, L1=0.5, L2=0.4):
    """J'(th) th' (Yakobian hosilasining tezlikka ko'paytmasi)."""
    w1, w12 = dth[0], dth.sum()
    return np.array([-L1 * np.cos(th[0]) * w1**2 - L2 * np.cos(th.sum()) * w12**2,
                     -L1 * np.sin(th[0]) * w1**2 - L2 * np.sin(th.sum()) * w12**2])

def circle_ref(t, c=np.array([0.45, 0.25]), r=0.1, Tc=1.0):
    w = 2 * np.pi / Tc
    return (c + r * np.array([np.cos(w * t), np.sin(w * t)]), r * w * np.array([-np.sin(w * t), np.cos(w * t)]),
            -r * w**2 * np.array([np.cos(w * t), np.sin(w * t)]))

def sim_task(mode, T=2.0, dt=1e-3, wn=20.0, p_model=P2R, payload=0.0):
    """(11.21)-(11.22): aylana bo'ylab ishchi organni boshqarish.
    mode='ct' -- vazifalar fazosidagi hisoblangan momentlar; 'jt' -- J^T PD + gravitatsiya."""
    p = p2r(payload); xd0 = circle_ref(0)[0]
    th = np.array([np.arctan2(xd0[1], xd0[0]) - 0.6, 1.2]); th = ik(xd0, th); dth = np.zeros(2)
    Kp, Kd = wn**2, 2 * wn; n = int(T / dt); E = np.zeros(n)
    for k in range(n):
        t = k * dt; xd, vd, ad = circle_ref(t); x = fk(th); J = jac(th); v = J @ dth
        M, cv, g = lagrange_2r(th, dth, p_model)
        if mode == 'ct':
            a_x = ad + Kd * (vd - v) + Kp * (xd - x)
            tau = M @ np.linalg.solve(J, a_x - jdot_qdot(th, dth)) + cv + g
        else:
            tau = J.T @ (2000.0 * (xd - x) + 60.0 * (vd - v)) + g
        Mt, ct, gt = lagrange_2r(th, dth, p)
        ddth = np.linalg.solve(Mt, tau - ct - gt); dth = dth + ddth * dt; th = th + dth * dt
        E[k] = np.linalg.norm(circle_ref(t + dt)[0] - fk(th))
    return np.arange(1, n + 1) * dt, E

def ik(x, th0, iters=50):
    th = th0.copy()
    for _ in range(iters): th = th + np.linalg.solve(jac(th), x - fk(th))
    return th

# ---------------- kuch, impedans va admittans boshqaruvi (11.6) ----------------
M_EE, KE, BE, XW = 2.0, 2.0e4, 50.0, 0.0      # kg, N/m, N s/m, devor holati, m

def wall_force(x, dx):
    """Muhit: elastik devor (x > XW bo'lganda kontakt), F = k_e (x - x_w) + b_e x'."""
    return max(0.0, KE * (x - XW) + BE * dx) if x > XW else 0.0

def sim_contact(mode, T=1.0, dt=1e-5, x0=-0.02, xd=0.02, Fd=20.0, K=None, B=None):
    """1 o'lchovli ishchi organ (massa M_EE) devorga yaqinlashadi.
    mode: 'pos' -- qattiq PD holat boshqaruvi; 'imp' -- impedans (11.26); 'force' -- PI kuch boshqaruvi (11.24).
    Qaytaradi: t, x, F (kontakt kuchi)."""
    n = int(T / dt); x, dx = x0, 0.0; Fi = 0.0; out = np.zeros((n, 3)); contact = False
    for k in range(n):
        F = wall_force(x, dx)
        if mode == 'pos':
            u = 2.0e4 * (xd - x) - 400.0 * dx
        elif mode == 'imp':
            Kv, Bv = (K or 1000.0), (B or 2 * np.sqrt((K or 1000.0) * M_EE))
            u = Kv * (xd - x) - Bv * dx          # (11.26): M_EE x'' + B x' + K (x - xd) = -F
        else:
            contact = contact or F > 1.0
            if not contact: u = 0.1 * 400.0 - 400.0 * dx      # kontaktgacha: 0,1 m/s tezlik bilan yaqinlashish
            else:
                Fi += (Fd - F) * dt; u = Fd + 1.0 * (Fd - F) + 30.0 * Fi - 60.0 * dx
        ddx = (u - F) / M_EE; dx += ddx * dt; x += dx * dt
        out[k] = (k * dt + dt, x, F)
    return out

def sim_admittance(T=1.0, dt=1e-5, x0=-0.02, xd=0.02, Ka=1000.0, Ma=2.0, Ba=None, Kpos=2.0e4):
    """(11.28): admittans -- o'lchangan kuch F dan virtual model Ma xr'' + Ba xr' + Ka (xr - xd) = -F
    bo'yicha xr topshiriq hisoblanadi, ichki qattiq holat konturi esa xr ni kuzatadi."""
    Ba = Ba if Ba is not None else 2 * np.sqrt(Ka * Ma)
    n = int(T / dt); x, dx, xr, dxr = x0, 0.0, x0, 0.0; out = np.zeros((n, 3))
    for k in range(n):
        F = wall_force(x, dx)
        ddxr = (-F - Ba * dxr - Ka * (xr - xd)) / Ma; dxr += ddxr * dt; xr += dxr * dt
        u = Kpos * (xr - x) + 2 * np.sqrt(Kpos * M_EE) * (dxr - dx) + F
        ddx = (u - F) / M_EE; dx += ddx * dt; x += dx * dt
        out[k] = (k * dt + dt, x, F)
    return out

if __name__ == '__main__':
    Mp, ts = second_order(20, 0.7); assert abs(Mp - 4.6) < 0.1 and abs(ts - 0.2857) < 1e-3
    print("barcha sinovlar o'tdi")
