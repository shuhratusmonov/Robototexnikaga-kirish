"""Robototexnikaga kirish darsligi, 2.3-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def wrap(a):
    """Burchakni [-pi, pi) oralig'iga keltirish."""
    return (a + np.pi) % (2*np.pi) - np.pi

def shortest_delta(th_a, th_b):
    """Tor (T^n) bo'yicha eng qisqa farq (2.3)."""
    return wrap(np.asarray(th_b) - np.asarray(th_a))

a = np.radians([170, -170]); b = np.radians([-170, 170])
print("oddiy ayirma:", np.degrees(b - a))
print("eng qisqa:   ", np.degrees(shortest_delta(a, b)).round(6))

# Sinovlar: natija [-180, 180) oralig'ida va a + delta = b (2*pi aniqligida)
d = shortest_delta(a, b)
assert np.all(np.abs(d) <= np.pi)
assert np.allclose(wrap(a + d - b), 0)
print("barcha sinovlar o'tdi")

def chizma():
    """Birinchi bo'g'im uchun uzun va eng qisqa burilish."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    t = np.linspace(0, 2*np.pi, 200); ax.plot(np.cos(t), np.sin(t), color="lightgray")
    uzun = np.linspace(a[0], b[0], 200); qisqa = a[0] + np.linspace(0, shortest_delta(a, b)[0], 50)
    ax.plot(0.9*np.cos(uzun), 0.9*np.sin(uzun), color="tab:red", lw=3, label="oddiy ayirma: -340 grad")
    ax.plot(1.1*np.cos(qisqa), 1.1*np.sin(qisqa), color="tab:green", lw=5, label="eng qisqa: 20 grad")
    for q, nom in ((a[0], "boshlanish 170°"), (b[0], "oxiri -170°")):
        ax.plot([0, np.cos(q)], [0, np.sin(q)], color="black", lw=1); ax.plot(np.cos(q), np.sin(q), "ko")
        ax.annotate(nom, (np.cos(q), np.sin(q)), (0.45*np.cos(q) - 0.1, 1.9*np.sin(q)), fontsize=9)
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.35, 1.35); ax.set_aspect("equal"); ax.legend(loc="upper center")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
