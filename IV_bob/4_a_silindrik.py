"""4-amaliy mashg'ulot namunasi. Silindrik robot: PoE (4.7) va URDF zanjiri (4.21), buyruq xatosini topish."""
import numpy as np
from kin import exp6, fk_space, screw_rev, screw_pri

L, H, e = 0.60, 0.90, 0.15                       # qo'l, ustun, asbob uchigacha, m
QOL, PANJARA = 1.10, 0.45                        # qo'lning to'liq uzunligi, panjaragacha masofa, m
th = [np.radians(60), 0.25, 0.30, np.radians(90)]
p = np.array([0.320, 0.854, 1.120])              # moslama markazi, m

def Tr(xyz, R=np.eye(3)):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = xyz
    return T

past = np.diag([1, -1, -1])                      # Rot(x, 180)
M = Tr([L, 0, H - e], past)
S = [screw_rev([0, 0, 1], [0, 0, 0]), screw_pri([0, 0, 1]),      # 4.11-jadval
     screw_pri([1, 0, 0]), screw_rev([1, 0, 0], [0, 0, H])]
# URDF: har bo'g'imning origin xyz va o'qi
J = [([0, 0, 0], [0, 0, 1, 0, 0, 0]), ([0, 0, H], [0, 0, 0, 0, 0, 1]),
     ([0, 0, 0], [0, 0, 0, 1, 0, 0]), ([L, 0, 0], [1, 0, 0, 0, 0, 0])]

def fk_urdf(th):                                                  # (4.21)
    U = np.eye(4)
    for (xyz, A), q in zip(J, th):
        U = U @ Tr(xyz) @ exp6(A, q)
    return U @ Tr([0, 0, -e], past)                               # asbob, fixed

def orqa_uch(th):
    """Qo'lning orqa uchi 3-zvenoda: faqat birinchi uch bo'g'im ko'paytiriladi."""
    return (fk_space(np.eye(4), S[:3], th[:3]) @ [L - QOL, 0, H, 1])[:3]

T = fk_space(M, S, th)
print("PoE: ", T[:3, 3].round(4), " URDF:", fk_urdf(th)[:3, 3].round(4))
print("farq, mm:", ((T[:3, 3] - p)*1000).round(1))
assert np.allclose(T[:3, 3], [0.3201, 0.8544, 1.15], atol=1e-4)
rng = np.random.default_rng(4)
for _ in range(300):
    q = rng.uniform([-2.6, 0, 0, -np.pi], [2.6, 0.6, 0.5, np.pi])
    assert np.allclose(fk_space(M, S, q), fk_urdf(q))
# Faqat balandlik farq qiladi, demak xato karetkada
th2 = [th[0], th[1] - (T[2, 3] - p[2]), *th[2:]]
print("tuzatilgan karetka buyrug'i:", round(th2[1], 3), "m")
T2 = fk_space(M, S, th2); assert np.linalg.norm(T2[:3, 3] - p) < 0.002
r0, r1 = (np.hypot(*orqa_uch([th[0], 0, d, 0])[:2]) for d in (0, th[2]))
print(f"orqa uch ustundan: qo'l tortilganda {r0:.2f} m, chiqarilganda {r1:.2f} m, panjara {PANJARA} m")
print(f"ustunni burishdan oldin qo'l kamida {r0 - PANJARA:.2f} m chiqariladi")
assert np.isclose(r0, 0.50) and np.isclose(r1, 0.20)
print("barcha sinovlar o'tdi")

def chizma():
    """Tepadan ko'rinish (orqa uch va panjara) hamda yondan ko'rinish (buyruq xatosi)."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.2)); u = np.array([np.cos(th[0]), np.sin(th[0])])
    a = np.linspace(0, 2*np.pi, 200); ax1.plot(PANJARA*np.cos(a), PANJARA*np.sin(a), "--", color="tab:red", label="panjaragacha masofa")
    for d, c, nom in ((0, "lightgray", "qo'l tortilgan: orqa uch panjaradan o'tib ketgan"), (th[2], "tab:blue", "qo'l 0,30 m chiqarilgan")):
        b, f = orqa_uch([th[0], 0, d, 0])[:2], (L + d)*u; ax1.plot([b[0], f[0]], [b[1], f[1]], color=c, lw=7, label=nom); ax1.plot(*b, "ko", ms=5)
    ax1.plot([(L + th[2])*u[0], T[0, 3]], [(L + th[2])*u[1], T[1, 3]], color="tab:orange", lw=4, label="ushlagich")
    ax1.plot(0, 0, "ks", ms=10); ax1.plot(*p[:2], "x", color="tab:red", ms=11, mew=3, label="moslama markazi")
    ax1.set_aspect("equal"); ax1.set_xlim(-0.6, 1.0); ax1.set_ylim(-0.95, 1.0); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m"); ax1.set_title("tepadan ko'rinish"); ax1.legend(fontsize=8, loc="lower center")
    for q, X, c, nom in ((th, T, "tab:blue", "pultdagi buyruq"), (th2, T2, "tab:green", "tuzatilgan buyruq")):
        z = H + q[1]; ax2.plot([L + q[2] - QOL, L + q[2]], [z, z], color=c, lw=5, label=f"{nom}: karetka {q[1]:.2f} m"); ax2.plot(L + q[2], X[2, 3], "o", color=c, ms=9)
    ax2.plot([0, 0], [0, 1.4], "k", lw=6); ax2.axhline(p[2], color="tab:red", ls="--", label="moslama balandligi")
    ax2.set_xlim(-0.5, 1.1); ax2.set_ylim(0.8, 1.4); ax2.set_xlabel("qo'l bo'ylab ustundan masofa, m"); ax2.set_ylabel("z, m"); ax2.set_title("yondan ko'rinish: 30 mm farq"); ax2.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
