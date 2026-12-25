"""Robototexnikaga kirish darsligi, 3.4-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def RpToTrans(R, p):                       # (3.15)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p
    return T

def TransInv(T):                           # (3.16)
    R, p = T[:3, :3], T[:3, 3]
    return RpToTrans(R.T, -R.T @ p)

D = np.radians
T_sw = RpToTrans(Rz(D(90)), [0.90, -0.30, 0.75])
T_wp = RpToTrans(Rz(D(45)), [0.20, 0.15, 0.05])
T_pt = RpToTrans(Rx(D(180)), [0, 0, 0.03])
T_ft = RpToTrans(np.eye(3), [0, 0, 0.18])

T_st = T_sw @ T_wp @ T_pt                  # a) (3.17)
T_sf = T_st @ TransInv(T_ft)               # b) (3.18)
print(T_st.round(4), "\nflanets:", T_sf[:3, 3].round(4))
assert np.allclose(T_st[:3, 3], [0.75, -0.10, 0.83])
assert np.allclose(T_sf[:3, 3], [0.75, -0.10, 1.01])
assert np.allclose(TransInv(T_st), np.linalg.inv(T_st))

T_sw2 = RpToTrans(Rz(D(92)), [0.95, -0.28, 0.75])      # c) stol ko'chirildi
T_st2 = T_sw2 @ T_wp @ T_pt
yaw = np.degrees(np.arctan2(T_st2[1, 0], T_st2[0, 0]))
print("yangi TCP:", T_st2[:3, 3].round(4), " burchak:", round(yaw, 1))
assert np.isclose(yaw, 137.0)

# Nuqtaning bir jinsli koordinatalari: barmoq uchi asbob tizimida
r_t = np.array([0.0, 0.04, 0.0, 1.0])
print("barmoq uchi bazada:", (T_st @ r_t)[:3].round(4))
print("barcha sinovlar o'tdi")

def chizma():
    """Yacheykadagi tizimlar zanjiri va stol surilgandagi yangi holat."""
    import matplotlib.pyplot as plt
    def uchlik(ax, R, p, L, nom=""):              # koordinata tizimi: x to'q sariq, y yashil, z ko'k
        for k, c in enumerate(("#D4481A", "tab:green", "tab:blue")):
            ax.quiver(*p, *(L*np.asarray(R)[:, k]), color=c, lw=2)
        ax.text(*p, "  " + nom)
    fig = plt.figure(figsize=(12.5, 5.5)); ax = fig.add_subplot(1, 2, 1, projection="3d")
    T_sp = T_sw @ T_wp; N = [("{s}", np.eye(4)), ("{w}", T_sw), ("{p}", T_sp), ("{t}", T_st), ("{f}", T_sf)]
    for nom, T in N: uchlik(ax, T[:3, :3], T[:3, 3], 0.12); ax.text(*(T[:3, 3] + {"{p}": [0, 0, -0.09], "{t}": [0.05, 0, 0.03]}.get(nom, [0, 0, 0.05])), nom)
    q = np.array([T[:3, 3] for _, T in N])
    ax.plot(*q[:4].T, "--", color="tab:purple", lw=2, label="stol orqali: T_sw T_wp T_pt"); ax.plot(*q[[0, 4, 3]].T, color="dimgray", lw=2, label="robot orqali: T_sf T_ft")
    ax.set_xlim(0, 1.0); ax.set_ylim(-0.5, 0.5); ax.set_zlim(0, 1.1); ax.set_box_aspect((1, 1, 1.1), zoom=1.1); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_zlabel("z, m"); ax.set_title("asbob uchiga ikki yo'l"); ax.legend(loc="upper left", fontsize=8)
    ax2 = fig.add_subplot(1, 2, 2)
    for A, B, c, nom in ((T_sw, T_st, "gray", "eski"), (T_sw2, T_st2, "tab:blue", "yangi")):
        k = np.array([A @ [x, y, 0, 1] for x, y in ((0, 0), (0.5, 0), (0.5, 0.4), (0, 0.4), (0, 0))])
        ax2.plot(k[:, 0], k[:, 1], color=c, ls="--" if nom == "eski" else "-", label=f"{nom} stol"); ax2.plot(*B[:2, 3], "o", color=c, ms=8, label=f"{nom} TCP ({B[0, 3]:.3f}; {B[1, 3]:.3f}) m")
        ax2.annotate("", B[:2, 3] + 0.1*B[:2, 0], B[:2, 3], arrowprops=dict(arrowstyle="->", color=c, lw=2))
    ax2.set_aspect("equal"); ax2.set_xlabel("x, m"); ax2.set_ylabel("y, m"); ax2.set_title("stol 5 sm va 2 gradus surildi, yuqoridan"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
