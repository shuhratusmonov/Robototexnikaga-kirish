"""XIII bob. G'ildirakli mobil robotlar: omni va mekanum g'ildirakli robot kinematikasi,
differensial (nogolonom) robot va avtomobil modeli, Li qavsi, Dubins yo'llari,
trayektoriyani kuzatish, odometriya va mobil manipulyator Yakobiani."""
import numpy as np

def wrap(a):
    """Burchakni (-pi, pi] oralig'iga keltirish."""
    return (a + np.pi) % (2 * np.pi) - np.pi

def rot(phi):
    return np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])

# ---------------- omni va mekanum g'ildirakli robot (13.1)-(13.3) ----------------
def H_mecanum(r, l, w):
    """(13.2): to'rt mekanum g'ildirakli robot, V_b = (omega, v_x, v_y) -> g'ildirak tezliklari u.
    G'ildiraklar: 1 -- old chap, 2 -- old o'ng, 3 -- orqa o'ng, 4 -- orqa chap (rolik burchagi +-45 gr)."""
    return np.array([[-l - w, 1, -1], [l + w, 1, 1], [l + w, 1, -1], [-l - w, 1, 1]]) / r

def H_omni3(r, d):
    """(13.1): uchta omni g'ildirakli robot (g'ildiraklar markazdan d masofada, 120 gr oraliqda,
    harakat yo'nalishi radiusga perpendikulyar). V_b = (omega, v_x, v_y)."""
    H = []
    for b in np.radians([90, 210, 330]):
        # g'ildirak (d cos b, d sin b) da, uning harakat yo'nalishi (-sin b, cos b)
        H.append([d, -np.sin(b), np.cos(b)])
    return np.array(H) / r

def body_to_space(phi, Vb):
    """(13.3): q_dot = (phi_dot, x_dot, y_dot) = [[1, 0], [0, R(phi)]] V_b."""
    return np.r_[Vb[0], rot(phi) @ Vb[1:]]

# ---------------- nogolonom robotlar (13.4)-(13.7) ----------------
def diff_drive(q, uL, uR, r, d):
    """(13.5): differensial yuritmali robot, q = (phi, x, y); d -- markazdan g'ildirakkacha masofa."""
    phi = q[0]
    v = r * (uL + uR) / 2; w = r * (uR - uL) / (2 * d)
    return np.array([w, v * np.cos(phi), v * np.sin(phi)])

def car(q, v, delta, L):
    """(13.6): avtomobil modeli (orqa o'q o'rtasi), rul burchagi delta, baza L."""
    return np.array([v * np.tan(delta) / L, v * np.cos(q[0]), v * np.sin(q[0])])

def pfaffian(q, qdot):
    """(13.4): g'ildirak yon tomonga sirpanmaslik sharti A(q) q_dot = 0, A = (0, sin phi, -cos phi)."""
    return np.sin(q[0]) * qdot[1] - np.cos(q[0]) * qdot[2]

def integrate(f, q0, T, dt=1e-3):
    q = np.array(q0, float)
    for _ in range(int(round(T / dt))):
        k1 = f(q); k2 = f(q + dt / 2 * k1); k3 = f(q + dt / 2 * k2); k4 = f(q + dt * k3)
        q = q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return q

# ---------------- boshqariluvchanlik: Li qavsi (13.8)-(13.9) ----------------
def g1(q): return np.array([0.0, np.cos(q[0]), np.sin(q[0])])   # oldinga harakat
def g2(q): return np.array([1.0, 0.0, 0.0])                      # joyida burilish

def lie_bracket(f, g, q, h=1e-6):
    """(13.8): [f, g] = (dg/dq) f - (df/dq) g (sonli hosilalar)."""
    def jac(F):
        return np.array([(F(q + h * e) - F(q - h * e)) / (2 * h) for e in np.eye(3)]).T
    return jac(g) @ f(q) - jac(f) @ g(q)

def bracket_maneuver(eps, q0=(0.0, 0.0, 0.0)):
    """(13.9): g1 bo'yicha eps, g2 bo'yicha eps, -g1 bo'yicha eps, -g2 bo'yicha eps."""
    q = np.array(q0, float)
    for f, s in ((g1, 1), (g2, 1), (g1, -1), (g2, -1)):
        q = integrate(lambda x: s * f(x), q, eps, dt=eps / 200)
    return q

# ---------------- Dubins yo'llari (13.10) ----------------
def dubins_csc(start, goal, rho):
    """(13.10): Dubins mashinasining CSC turidagi (LSL, RSR, LSR, RSL) yo'llari uzunliklari.
    start/goal = (x, y, phi). Qaytaradi: {tur: (uzunlik, (burilish1, to'g'ri, burilish2))}."""
    out = {}
    for t in ('LSL', 'RSR', 'LSR', 'RSL'):
        s1 = 1 if t[0] == 'L' else -1; s2 = 1 if t[2] == 'L' else -1
        p0, h0 = np.array(start[:2], float), start[2]; p1, h1 = np.array(goal[:2], float), goal[2]
        c0 = p0 + s1 * rho * np.array([-np.sin(h0), np.cos(h0)])
        c1 = p1 + s2 * rho * np.array([-np.sin(h1), np.cos(h1)])
        D = c1 - c0; dist = np.linalg.norm(D)
        if s1 == s2:
            if dist < 1e-12: continue
            th = np.arctan2(D[1], D[0]); S = dist
        else:
            if dist < 2 * rho: continue
            S = np.sqrt(dist**2 - 4 * rho**2)
            th = np.arctan2(D[1], D[0]) + s1 * np.arcsin(2 * rho / dist)
        a1 = (s1 * (th - h0)) % (2 * np.pi); a2 = (s2 * (h1 - th)) % (2 * np.pi)
        out[t] = (rho * (a1 + a2) + S, (a1, S, a2))
    return out

def follow_csc(start, t, segs, rho, n=400):
    """CSC yo'lini simulyatsiya qilib, oxirgi holatni va nuqtalarni qaytaradi (tekshirish uchun)."""
    x, y, h = start; pts = [(x, y)]
    for k, L in ((t[0], segs[0] * rho), ('S', segs[1]), (t[2], segs[2] * rho)):
        s = 0 if k == 'S' else (1 if k == 'L' else -1)
        for _ in range(n):
            dl = L / n
            x += dl * np.cos(h + s * dl / rho / 2); y += dl * np.sin(h + s * dl / rho / 2); h += s * dl / rho
            pts.append((x, y))
    return np.array([x, y, h]), np.array(pts)

# ---------------- trayektoriyani kuzatish (13.11)-(13.12) ----------------
def track(q0, ref, T, kx=1.0, ky=4.0, kphi=2.0, dt=1e-3):
    """(13.11)-(13.12): differensial robot uchun Kanayama kuzatish qonuni. ref(t) -> (q_r, v_r, w_r).
    Qaytaradi: vaqt, holatlar, xatoliklar (e_x, e_y, e_phi) jurnali."""
    q = np.array(q0, float); log = []
    for k in range(int(round(T / dt)) + 1):
        t = k * dt; qr, vr, wr = ref(t)
        d = qr[1:] - q[1:]; c, s = np.cos(q[0]), np.sin(q[0])
        ex, ey, ep = c * d[0] + s * d[1], -s * d[0] + c * d[1], wrap(qr[0] - q[0])
        v = vr * np.cos(ep) + kx * ex
        w = wr + vr * (ky * ey + kphi * np.sin(ep))
        log.append((t, *q, ex, ey, ep, v, w))
        q = q + dt * np.array([w, v * np.cos(q[0] + w * dt / 2), v * np.sin(q[0] + w * dt / 2)])
    return np.array(log)

def circle_ref(R=1.0, v=0.5):
    w = v / R
    return lambda t: (np.array([w * t + np.pi / 2, R * np.cos(w * t), R * np.sin(w * t)]), v, w)

# ---------------- odometriya (13.13)-(13.14) ----------------
def odom_step(q, dthL, dthR, r, d):
    """(13.13)-(13.14): enkoder ortirmalaridan holatni yangilash (o'rta burchak usuli)."""
    ds = r * (dthL + dthR) / 2; dphi = r * (dthR - dthL) / (2 * d)
    phi = q[0] + dphi / 2
    return np.array([q[0] + dphi, q[1] + ds * np.cos(phi), q[2] + ds * np.sin(phi)])

def square_commands(side, r, d, n=200):
    """Kvadrat (soat strelkasiga qarshi) uchun nominal model bo'yicha g'ildirak burchaklari ortirmalari."""
    cmds = []
    for _ in range(4):
        th = side / r / n; cmds += [(th, th)] * n
        a = (np.pi / 2) * d / r / n; cmds += [(-a, a)] * n
    return cmds

def run_odometry(cmds, rL, rR, d_true, r_nom, d_nom, slip=0.0, rng=None):
    """Haqiqiy robot (rL, rR, d_true) va odometriya (nominal r, d) holatlari; slip -- tasodifiy
    nisbiy sirpanish (har qadamda normal taqsimot, standart og'ish slip)."""
    q_true = np.zeros(3); q_od = np.zeros(3)
    for a, b in cmds:
        na, nb = (1 + slip * rng.standard_normal(2)) if slip else (1.0, 1.0)
        dsL, dsR = rL * a * na, rR * b * nb
        q_true = odom_step(q_true, dsL, dsR, 1.0, d_true)
        q_od = odom_step(q_od, a, b, r_nom, d_nom)
    return q_true, q_od

# ---------------- mobil manipulyator (13.15)-(13.16) ----------------
def mm_fk(q, L1=0.4, L2=0.3, ax=0.2):
    """Mekanum asos (phi, x, y) va 2R qo'l (th1, th2): ishchi organ holati (x, y)."""
    phi, x, y, t1, t2 = q
    pa = np.array([ax + L1 * np.cos(t1) + L2 * np.cos(t1 + t2), L1 * np.sin(t1) + L2 * np.sin(t1 + t2)])
    return np.array([x, y]) + rot(phi) @ pa

def mm_jacobian(q, h=1e-7):
    """(13.15): J_e = [J_asos  J_qo'l] (2 x 5, sonli)."""
    return np.array([(mm_fk(q + h * e) - mm_fk(q - h * e)) / (2 * h) for e in np.eye(5)]).T

def mm_rates(q, v, W):
    """(13.16): vaznli psevdoteskari: q_dot = W^-1 J^T (J W^-1 J^T)^-1 v."""
    J = mm_jacobian(q); Wi = np.linalg.inv(W)
    return Wi @ J.T @ np.linalg.solve(J @ Wi @ J.T, v)

if __name__ == '__main__':
    H = H_mecanum(0.05, 0.2, 0.15)
    assert np.allclose(H @ [0, 1, 0], 20) and np.allclose(H @ [0, 0, 1], [-20, 20, -20, 20])
    q = integrate(lambda x: diff_drive(x, 10, 10, 0.05, 0.2), [0, 0, 0], 1.0)
    assert np.allclose(q, [0, 0.5, 0], atol=1e-9)
    assert np.allclose(lie_bracket(g1, g2, np.zeros(3)), [0, 0, -1], atol=1e-6)
    for t, (Lp, segs) in dubins_csc((0, 0, 0), (4, 3, np.pi / 2), 1.0).items():
        qe, _ = follow_csc((0, 0, 0), t, segs, 1.0)
        assert np.allclose(qe[:2], (4, 3), atol=1e-3) and abs(wrap(qe[2] - np.pi / 2)) < 1e-6, t
    print("barcha sinovlar o'tdi")
