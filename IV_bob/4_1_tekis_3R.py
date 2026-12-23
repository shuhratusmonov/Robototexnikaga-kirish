"""4.1. Tekis 3R manipulyatorning to'g'ri kinematikasi: formula va matritsalar zanjiri."""
import numpy as np

def Rz_tr(t, a):
    """Rot(z, t) so'ng x bo'ylab a ga siljish: T_{i-1,i}"""
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0, a*c], [s, c, 0, a*s], [0, 0, 1, 0], [0, 0, 0, 1]])

def fk_3r_formula(L, th):
    c = np.cumsum(th)                                   # th1, th1+th2, th1+th2+th3
    x = np.sum(L * np.cos(c)); y = np.sum(L * np.sin(c))
    return x, y, c[-1]                                  # (4.2)

def fk_3r_chain(L, th):
    T = np.eye(4); a_prev = 0.0
    for Li, ti in zip(L, th):                           # (4.3)-(4.4): T04 = T01 T12 T23 T34
        T = T @ Rz_tr(0, a_prev) @ Rz_tr(ti, 0); a_prev = Li
    return T @ Rz_tr(0, a_prev)

L = np.array([0.40, 0.30, 0.10]); th = np.radians([30, 45, -45])
x, y, phi = fk_3r_formula(L, th); T04 = fk_3r_chain(L, th)
print(f"x = {x:.4f} m, y = {y:.4f} m, phi = {np.degrees(phi):.1f} deg")
print(np.round(T04, 4))
assert np.allclose(T04[:2, 3], [x, y]) and np.isclose(np.arctan2(T04[1, 0], T04[0, 0]), phi)
assert np.allclose([x, y], [0.5107, 0.5398], atol=1e-4)
# Ishchi fazo chegarasi: |p| <= L1+L2+L3
rng = np.random.default_rng(1)
for _ in range(1000):
    q = rng.uniform(-np.pi, np.pi, 3); px, py, _ = fk_3r_formula(L, q)
    assert np.hypot(px, py) <= L.sum() + 1e-12
print("barcha sinovlar o'tdi")

def chizma():
    """3R manipulyatorning holati."""
    import matplotlib.pyplot as plt
    c = np.cumsum(th); P = np.vstack([np.zeros(2), np.cumsum(np.c_[L*np.cos(c), L*np.sin(c)], axis=0)])
    fig, ax = plt.subplots(figsize=(6, 6))
    a = np.linspace(0, 2*np.pi, 300); ax.plot(L.sum()*np.cos(a), L.sum()*np.sin(a), "--", color="gray", lw=1)
    for i, rang in enumerate(("tab:blue", "tab:orange", "tab:green")):
        ax.plot(P[i:i+2, 0], P[i:i+2, 1], lw=6, color=rang, label=f"{i+1}-zveno")
    ax.plot(P[:-1, 0], P[:-1, 1], "ko", ms=9); ax.plot(*P[-1], "ro", ms=9, label="ishchi organ")
    ax.set_title(f"x = {x:.4f} m, y = {y:.4f} m, phi = {np.degrees(phi):.1f} grad")
    ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_aspect("equal"); ax.legend(loc="lower left")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
