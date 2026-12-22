"""Robototexnikaga kirish darsligi, 2.5-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

L0, L1, L2, L3 = 0.40, 0.10, 0.35, 0.30

def g(t1, t23):
    """Konturni yopish tenglamalari (2.7)-(2.8)."""
    t2, t3 = t23
    return np.array([L1*np.cos(t1) + L2*np.cos(t2) - L3*np.cos(t3) - L0,
                     L1*np.sin(t1) + L2*np.sin(t2) - L3*np.sin(t3)])

def solve_fourbar(t1, guess, tol=1e-12):
    x = np.array(guess, float)
    for _ in range(50):                      # Nyuton-Rafson iteratsiyalari
        t2, t3 = x
        J = np.array([[-L2*np.sin(t2),  L3*np.sin(t3)],
                      [ L2*np.cos(t2), -L3*np.cos(t3)]])
        dx = np.linalg.solve(J, -g(t1, x))
        x += dx
        if np.linalg.norm(dx) < tol:
            return x
    raise RuntimeError("yaqinlashmadi")

sol = solve_fourbar(np.radians(60), np.radians([30, 90]))
print("theta2, theta3 =", np.degrees(sol).round(2))
assert np.allclose(g(np.radians(60), sol), 0, atol=1e-10)

def drive(q, v, w, T, n=1000):
    """Differensial yuritmali robot modeli (2.11), Eyler usuli."""
    x, y, f = q; dt = T/n
    for _ in range(n):
        x += v*np.cos(f)*dt; y += v*np.sin(f)*dt; f += w*dt
    return np.array([x, y, f])

q = np.zeros(3)
for v, w in [(0.5, 0), (0, 0.5), (-0.5, 0), (0, -0.5)]:
    q = drive(q, v, w, 1.0)
print("yakuniy konfiguratsiya:", q.round(4))
assert np.allclose(q, [0.5 - 0.5*np.cos(0.5), -0.5*np.sin(0.5), 0], atol=1e-3)
print("barcha sinovlar o'tdi")
