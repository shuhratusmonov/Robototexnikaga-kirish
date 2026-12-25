"""Robototexnikaga kirish darsligi, 3.2-paragraf.
To'liq dastur: hisoblash va sinovlar."""
import numpy as np

def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

def is_SO3(R, tol=1e-9):
    return np.allclose(R.T @ R, np.eye(3), atol=tol) and np.isclose(np.linalg.det(R), 1)

def project_SO3(M):
    """Eng yaqin aylanish matritsasi (SVD)."""
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R

D = np.radians
R_st = Rz(D(30)) @ Rx(D(180))                 # a)
p_s = R_st @ np.array([0, 0, 0.15])          # b)
z_fix = (Rx(D(10)) @ R_st)[:, 2]              # c) qo'zg'almas o'q atrofida
z_body = (R_st @ Rx(D(10)))[:, 2]             # c) jism o'qi atrofida
print(R_st.round(4), p_s.round(4), z_fix.round(3), z_body.round(3), sep="\n")
assert is_SO3(R_st) and np.allclose(p_s, [0, 0, -0.15])
assert np.isclose(np.degrees(np.arccos(-z_fix[2])), 10)
assert np.isclose(np.degrees(np.arccos(-z_body[2])), 10)

# 10 000 ta kichik aylanish: xatolar yig'iladi, so'ng proyeksiya
R = np.eye(3)
dR = (Rz(1e-3) @ Rx(2e-3)).astype(np.float32)
for _ in range(10000):
    R = (R @ dR).astype(np.float32)
err = np.abs(R.T @ R - np.eye(3)).max()
R_fix = project_SO3(R.astype(float))
print(f"ortogonallik xatosi: {err:.1e} -> {np.abs(R_fix.T @ R_fix - np.eye(3)).max():.1e}")
assert is_SO3(R_fix)
print("barcha sinovlar o'tdi")

def chizma():
    """Ikki xil og'dirish va kichik burilishlarda yig'iladigan xato."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 5)); ax = fig.add_subplot(1, 2, 1); a = np.linspace(0, 2*np.pi, 200); rad = 150*np.sin(D(10))
    ax.plot(rad*np.cos(a), rad*np.sin(a), ":", color="gray"); ax.plot(0, 0, "ko", mfc="white", ms=9, label="tik holatda so'rg'ich uchi")
    for v, c, nom in (([1, 0], "tab:red", "x_s"), (R_st[:2, 0], "tab:pink", "x_t")):
        ax.annotate("", 36*np.array(v), (0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=1.5)); ax.text(*(38*np.array(v)), nom, color=c)
    for z, c, nom in ((z_fix, "tab:orange", "x_s atrofida 10 grad"), (z_body, "tab:purple", "x_t atrofida 10 grad")):
        ax.plot([0, 150*z[0]], [0, 150*z[1]], color=c, lw=3); ax.plot(150*z[0], 150*z[1], "o", color=c, ms=10, label=nom)
    ax.set_xlim(-45, 48); ax.set_ylim(-40, 45); ax.set_aspect("equal"); ax.set_xlabel("x, mm"); ax.set_ylabel("y, mm"); ax.set_title(f"yuqoridan: uch ikkala holda {rad:.0f} mm siljiydi, tomoni boshqa"); ax.legend(loc="lower left", fontsize=8); ax.grid(alpha=0.3)
    ax2 = fig.add_subplot(1, 2, 2); n = np.arange(0, 10001, 100)
    for tuzat, c, nom in ((False, "tab:red", "tuzatilmagan"), (True, "tab:green", "har 2000 qadamda SVD")):
        Q = np.eye(3, dtype=np.float32); e = [0.0]
        for i in range(1, 10001):
            Q = (Q @ dR).astype(np.float32)
            if tuzat and i % 2000 == 0: Q = project_SO3(Q.astype(float)).astype(np.float32)
            if i % 100 == 0: e.append(np.abs(Q.astype(float).T @ Q - np.eye(3)).max())
        ax2.plot(n, e, color=c, label=nom)
    ax2.set_xlabel("kichik burilishlar soni"); ax2.set_ylabel("ortogonallik xatosi"); ax2.set_title("yaxlitlash xatosi yig'iladi"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
