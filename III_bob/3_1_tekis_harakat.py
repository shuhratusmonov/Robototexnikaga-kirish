"""Robototexnikaga kirish darsligi, 3.1-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def T2(theta_deg, x, y):
    """Tekislikdagi bir jinsli almashtirish matritsasi (3.2)."""
    t = np.radians(theta_deg)
    return np.array([[np.cos(t), -np.sin(t), x],
                     [np.sin(t),  np.cos(t), y],
                     [0.0,        0.0,       1.0]])

T_sc = T2(90, 0.80, -0.20)       # kamera robot bazasida (kalibrovka)
T_cp = T2(30, 0.12, 0.05)        # detal kamera tizimida
T_sp = T_sc @ T_cp               # (3.3)
ang = np.degrees(np.arctan2(T_sp[1, 0], T_sp[0, 0]))
print("detal holati:", T_sp[:2, 2].round(4), " burchak:", round(ang, 2))
grip = min((ang, ang - 180, ang + 180), key=abs)   # ushlagich simmetriyasi
print("asbob burchagi:", round(grip, 2))
assert np.allclose(T_sp[:2, 2], [0.75, -0.08]) and np.isclose(ang, 120)
assert np.allclose(np.linalg.inv(T_sp) @ T_sp, np.eye(3))

# Aylanuvchi stol: tezlik vinti (omega, vx, vy) va nuqta tezligi (3.4)
w, c = 0.5, np.array([0.6, 0.4])
v = np.array([w*c[1], -w*c[0]])
r = np.array([0.9, 0.4])
r_dot = v + w*np.array([-r[1], r[0]])
center = np.array([-v[1], v[0]]) / w      # oniy aylanish markazi
print("tezlik vinti:", w, v, " tezlik:", r_dot, " markaz:", center)
assert np.allclose(r_dot, [0.0, 0.15]) and np.allclose(center, c)
print("barcha sinovlar o'tdi")

def chizma():
    """Robot bazasi, kamera va detal koordinata tizimlari."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for T, nom, d in ((np.eye(3), "{s} baza", (-30, -16)), (T_sc, "{c} kamera", (10, -8)), (T_sp, "{p} detal", (-62, 6))):
        o = T[:2, 2]
        for k, c in ((0, "#D4481A"), (1, "tab:green")):
            ax.annotate("", o + 0.12*T[:2, k], o, arrowprops=dict(arrowstyle="->", color=c, lw=2))
        ax.plot(*o, "ko", ms=5); ax.annotate(nom, o, d, textcoords="offset points")
    ax.plot([0, T_sc[0, 2], T_sp[0, 2]], [0, T_sc[1, 2], T_sp[1, 2]], ":", color="gray")
    ax.set_xlim(-0.15, 1.05); ax.set_ylim(-0.4, 0.3); ax.set_aspect("equal")
    ax.set_title("to'q sariq - x o'qi, yashil - y o'qi"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m")
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
