"""VI bob: tekis 2R va 3R manipulyatorlar uchun analitik teskari kinematika (6.4)-(6.7)."""
import numpy as np
L1, L2, L3 = 0.40, 0.30, 0.10

def fk_2R(t1, t2):                                                   # (5.2)
    return np.array([L1*np.cos(t1) + L2*np.cos(t1 + t2), L1*np.sin(t1) + L2*np.sin(t1 + t2)])

def ik_2R(x, y, elbow=1):
    """elbow = +1: 'tirsak pastda' (theta2 > 0), -1: 'tirsak yuqorida'."""
    c2 = (x*x + y*y - L1*L1 - L2*L2) / (2*L1*L2)                    # (6.4)
    if abs(c2) > 1 + 1e-12:
        raise ValueError("nuqta ishchi fazodan tashqarida (6.2)")
    c2 = np.clip(c2, -1, 1)
    t2 = np.arctan2(elbow*np.sqrt(1 - c2*c2), c2)                   # (6.5)
    t1 = np.arctan2(y, x) - np.arctan2(L2*np.sin(t2), L1 + L2*np.cos(t2))   # (6.6)
    return t1, t2

def n_solutions(x, y, tol=1e-12):
    r = np.hypot(x, y)
    if r < abs(L1 - L2) - tol or r > L1 + L2 + tol: return 0
    if abs(r - abs(L1 - L2)) < 1e-9 or abs(r - (L1 + L2)) < 1e-9: return 1
    return 2

def fk_3R(th):                                                       # (4.2)
    a = np.cumsum(th); Ls = (L1, L2, L3)
    return np.array([sum(L*np.cos(b) for L, b in zip(Ls, a)), sum(L*np.sin(b) for L, b in zip(Ls, a)), a[-1]])

def ik_3R(x, y, phi, elbow=1):                                       # (6.7)
    xw, yw = x - L3*np.cos(phi), y - L3*np.sin(phi)
    t1, t2 = ik_2R(xw, yw, elbow)
    return np.array([t1, t2, phi - t1 - t2])

def wrap(a):
    return (np.asarray(a) + np.pi) % (2*np.pi) - np.pi
