"""4.6. URDF faylidan to'g'ri kinematika: bo'g'imlar zanjiri va PoE ni taqqoslash."""
import numpy as np, xml.etree.ElementTree as ET, pathlib
from kin import exp6, fk_space, screw_rev

def rpy(r, p, y):                           # URDF: qo'zg'almas o'qlar, avval x, so'ng y, z
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx
def origin(j):
    o = j.find("origin"); T = np.eye(4)
    if o is not None:
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        T[:3, :3] = rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
    return T
root = ET.parse(pathlib.Path(__file__).with_name("robot_3R.urdf")).getroot()
joints = root.findall("joint")              # bu faylda zanjir tartibida yozilgan
def fk_urdf(th):                            # (4.21): T = П T_origin,i * Rot(axis_i, th_i)
    T = np.eye(4); k = 0
    for j in joints:
        T = T @ origin(j)
        if j.get("type") in ("revolute", "continuous"):
            a = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            T = T @ exp6(np.r_[a, 0, 0, 0], th[k]); k += 1
    return T
# URDF dan PoE parametrlari: nol holatda bo'g'im tizimlari (4.22)
T = np.eye(4); S = []
for j in joints:
    T = T @ origin(j)
    if j.get("type") != "fixed":
        a = np.array([float(v) for v in j.find("axis").get("xyz").split()])
        S.append(screw_rev(T[:3, :3] @ a, T[:3, 3]))
M = T
print("M =\n", np.round(M, 3)); print("S =\n", np.round(np.array(S), 3))
th = np.radians([30, 45, -45])
assert np.allclose(fk_urdf(th), fk_space(M, S, th))
assert np.allclose(fk_urdf(th)[:3, 3], [0.5107, 0.5398, 0.22], atol=1e-4)
lim = [(float(j.find("limit").get("lower")), float(j.find("limit").get("upper"))) for j in joints if j.find("limit") is not None]
assert all(lo <= t <= hi for t, (lo, hi) in zip(th, lim))
print("barcha sinovlar o'tdi")

def chizma():
    """URDF zanjiridan o'qilgan robot, yuqoridan: nol holat va berilgan burchaklar."""
    import matplotlib.pyplot as plt
    def zanjir(q):
        T = np.eye(4); k = 0; P = [T]
        for j in joints:
            T = T @ origin(j)
            if j.get("type") != "fixed":
                T = T @ exp6(np.r_[[float(v) for v in j.find("axis").get("xyz").split()], 0, 0, 0], q[k]); k += 1
            P.append(T)
        return P
    fig, ax = plt.subplots(figsize=(8, 6.5)); nomlar = [j.get("name") for j in joints]
    for q, a in ((np.zeros(3), 0.25), (th, 1.0)):
        P = zanjir(q); x = np.array([T[:2, 3] for T in P[1:]])
        for i, c in enumerate(("tab:blue", "tab:orange", "tab:green")): ax.plot(x[i:i+2, 0], x[i:i+2, 1], color=c, lw=8, alpha=a, solid_capstyle="round", label=f"link{i+1}" if a == 1 else None)
        ax.plot(x[:, 0], x[:, 1], "ko", ms=6, alpha=a)
        for T, nom in zip(P[1:], nomlar):
            for k, c in ((0, "tab:red"), (1, "tab:green")): ax.annotate("", T[:2, 3] + 0.09*T[:2, k], T[:2, 3], arrowprops=dict(arrowstyle="->", color=c, lw=1.8, alpha=a))
            if a == 1: ax.annotate(nom, T[:2, 3], (10, -16), textcoords="offset points", fontsize=9)
    p = fk_space(M, S, th)[:2, 3]; ax.plot(*p, "x", color="tab:red", ms=14, mew=3, label="PoE natijasi")
    ax.set_xlim(-0.15, 1.0); ax.set_ylim(-0.15, 0.75); ax.set_aspect("equal"); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.grid(alpha=0.3); ax.legend(loc="upper right")
    ax.set_title("URDF zanjiri va PoE bitta nuqtani beradi (och rang - nol holat)"); fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
