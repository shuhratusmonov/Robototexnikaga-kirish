"""Robototexnikaga kirish darsligi, 2.6-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

L1, L2 = 0.40, 0.30
LIM1, LIM2 = np.radians([-60, 60]), np.radians([-150, 150])

def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi

def ik_2r(x, y):
    """Tekis 2R manipulyator teskari kinematikasining ikki yechimi."""
    c2 = (x*x + y*y - L1**2 - L2**2) / (2*L1*L2)
    c2 = np.clip(c2, -1, 1)
    sols = []
    for s in (1, -1):
        t2 = s*np.arccos(c2)
        t1 = wrap(np.arctan2(y, x) - np.arctan2(L2*np.sin(t2), L1 + L2*np.cos(t2)))
        sols.append((t1, t2))
    return sols, np.abs((x*x + y*y - L1**2 - L2**2) / (2*L1*L2)) <= 1

def allowed(t1, t2):
    return (LIM1[0] <= t1) & (t1 <= LIM1[1]) & (LIM2[0] <= t2) & (t2 <= LIM2[1])

for name, (x, y) in {"P": (0.30, 0.45), "Q": (-0.20, 0.50), "R": (0.50, -0.30)}.items():
    sols, inside = ik_2r(x, y)
    ok = [bool(inside and allowed(*s)) for s in sols]
    print(name, [np.degrees(s).round(1).tolist() for s in sols], ok)

# Ishchi fazo yuzasi: katakchalar usuli
n = 1200; g = np.linspace(-0.7, 0.7, n); h = g[1] - g[0]
X, Y = np.meshgrid(g, g)
sols, inside = ik_2r(X, Y)
reach = inside & (allowed(*sols[0]) | allowed(*sols[1]))
print(f"yuza: chegaralarsiz {inside.sum()*h*h:.3f}, chegaralar bilan {reach.sum()*h*h:.3f} m^2")
assert abs(inside.sum()*h*h - np.pi*(0.7**2 - 0.1**2)) < 0.01
print("barcha sinovlar o'tdi")

def chizma():
    """Ishchi fazo: bo'g'im chegaralari bilan va chegaralarsiz."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.contourf(X, Y, inside.astype(int) + reach, levels=[0.5, 1.5, 2.5], colors=["lightgray", "tab:blue"], alpha=0.6)
    for name, (x, y) in {"P": (0.30, 0.45), "Q": (-0.20, 0.50), "R": (0.50, -0.30)}.items():
        s, ich = ik_2r(x, y); ok = ich and any(allowed(*q) for q in s)
        ax.plot(x, y, "o", color="tab:green" if ok else "red", ms=9); ax.annotate(name, (x, y), (7, 7), textcoords="offset points")
    ax.plot(0, 0, "ks"); ax.set_aspect("equal"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m")
    ax.set_title("ko'k - yetiladigan zona, kulrang - chegaralar taqiqlagan zona")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
