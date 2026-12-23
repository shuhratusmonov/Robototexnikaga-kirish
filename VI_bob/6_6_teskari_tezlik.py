"""6.6-paragraf. Teskari tezliklar va yopiq kontur: (6.23)-(6.28)."""
import numpy as np

def J3(t, L=(0.40, 0.30, 0.10)):
    a = np.cumsum(t); J = np.zeros((2, 3))
    for i in range(3):
        J[0, i] = -sum(L[j]*np.sin(a[j]) for j in range(i, 3)); J[1, i] = sum(L[j]*np.cos(a[j]) for j in range(i, 3))
    return J

g, a, b, c = 0.40, 0.10, 0.35, 0.30
def G(t1, q):                                                        # (6.27)
    return np.array([a*np.cos(t1) + b*np.cos(q[0]) - c*np.cos(q[1]) - g,
                     a*np.sin(t1) + b*np.sin(q[0]) - c*np.sin(q[1])])
def Jp(q): return np.array([[-b*np.sin(q[0]), c*np.sin(q[1])], [b*np.cos(q[0]), -c*np.cos(q[1])]])
def Ja(t1): return np.array([-a*np.sin(t1), a*np.cos(t1)])

def solve_loop(t1, q0, tol=1e-12):
    q = np.array(q0, float); hist = []
    for k in range(30):
        r = G(t1, q); hist.append((np.degrees(q).copy(), np.linalg.norm(r)))
        if np.linalg.norm(r) < tol: return q, hist
        q = q - np.linalg.solve(Jp(q), r)
    raise RuntimeError('yaqinlashmadi')

if __name__ == '__main__':
    t = np.radians([30, 45, -45]); J = J3(t); Jd = np.linalg.pinv(J)
    v = np.array([0.1, 0.0]); dth = Jd @ v                           # (6.23)
    print('eng kichik normali yechim:', dth.round(4), 'norma', round(np.linalg.norm(dth), 4))
    assert np.allclose(J @ dth, v)
    N = np.eye(3) - Jd @ J; dth2 = dth + N @ [0, 0, 1.0]             # (6.24)
    assert np.allclose(J @ dth2, v) and np.linalg.norm(dth2) > np.linalg.norm(dth)
    L1, L2 = 0.40, 0.30; t2 = np.radians(2)
    J2 = np.array([[0 - L2*np.sin(t2), -L2*np.sin(t2)], [L1 + L2*np.cos(t2), L2*np.cos(t2)]])
    for lam in (0, 0.005, 0.02):                                     # (6.25)
        d = J2.T @ np.linalg.solve(J2 @ J2.T + lam**2*np.eye(2), [0.2, 0])
        print(f'lambda={lam}: dtheta={d.round(3)}, haqiqiy tezlik={(J2 @ d).round(4)}')
    s, l = min(a, b, c, g), max(a, b, c, g); assert s + l <= a + b + c + g - s - l and s == a   # Grasgof
    q, hist = solve_loop(np.radians(60), np.radians([20, 80]))
    for h in hist: print('  ', h[0].round(4), f'{h[1]:.1e}')
    assert np.allclose(np.degrees(q), [36.0227, 102.8903], atol=1e-4)
    qd = -np.linalg.solve(Jp(q), Ja(np.radians(60))) * 10.0          # (6.28)
    print('passiv tezliklar:', qd.round(3), 'rad/s; uzatish burchagi', np.degrees(q[1] - q[0]).round(1))
    h = 1e-6; q2, _ = solve_loop(np.radians(60) + h*10, q)
    assert np.allclose((q2 - q)/h, qd, atol=1e-4)
    mus = []; qq = q.copy()
    for t1 in np.radians(np.arange(60, 420, 2)):
        qq, _ = solve_loop(t1, qq); mus.append(np.degrees(qq[1] - qq[0]))
    print('uzatish burchagi oralig\'i:', round(min(mus), 1), '...', round(max(mus), 1))
    print("barcha sinovlar o'tdi")

def chizma():
    """To'rt zvenoli mexanizm va uzatish burchagining o'zgarishi."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5)); t1 = np.radians(60)
    A = a * np.array([np.cos(t1), np.sin(t1)]); B = A + b * np.array([np.cos(q[0]), np.sin(q[0])])
    for P, Q, rang, nom in (([0, 0], A, "tab:blue", "krivoship"), (A, B, "tab:orange", "shatun"), ([g, 0], B, "tab:green", "koromislo")):
        ax1.plot([P[0], Q[0]], [P[1], Q[1]], "o-", color=rang, lw=5, mfc="white", label=nom)
    ax1.plot([0, g], [0, 0], "k", lw=2); ax1.set_aspect("equal"); ax1.legend(); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m"); ax1.set_title("krivoship burchagi 60 grad")
    ax2.plot(np.arange(60, 420, 2), mus); ax2.set_xlabel("krivoship burchagi, grad"); ax2.set_ylabel("uzatish burchagi, grad")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
