"""5.3-paragraf. Kollaborativ robotning jismga bog'langan Yakobiani: (5.14)-(5.16)."""
import numpy as np
from kin import fk_space, fk_body, jacobian_body, jacobian_space, Ad, Tinv, log6
from robot6 import M, S

B = [Ad(Tinv(M)) @ s for s in S]                                       # (4.15)

if __name__ == '__main__':
    print('B_i:\n', np.array(B).round(3))
    th = np.radians([30, -60, 90, -120, -90, 0])
    T = fk_space(M, S, th)
    Jb = jacobian_body(B, th)                                          # (5.14)
    print('J_b =\n', Jb.round(4))
    assert np.allclose(Jb[:, -1], B[-1])
    assert np.allclose(jacobian_space(S, th), Ad(T) @ Jb)              # (5.15)
    dth = np.array([0.2, 0.1, -0.1, 0, 0.3, 0.5])
    Vb = Jb @ dth
    p_dot = T[:3, :3] @ Vb[3:]                                         # (5.16)
    Vs = jacobian_space(S, th) @ dth
    assert np.allclose(p_dot, Vs[3:] + np.cross(Vs[:3], T[:3, 3]))     # (5.9)
    h = 1e-6
    Vb_num = log6(Tinv(T) @ fk_body(M, B, th + h*dth)) / h
    assert np.allclose(Vb, Vb_num, atol=1e-5)
    v = np.linalg.norm(p_dot)
    print('V_b =', Vb.round(4)); print('flanets tezligi:', p_dot.round(4), f'|v| = {v*1000:.0f} mm/s')
    assert v < 0.250, "qo'lda boshqarishda 250 mm/s chegarasi"
    rng = np.random.default_rng(2)
    for _ in range(300):
        t = rng.uniform(-np.pi, np.pi, 6)
        Js, Jb = jacobian_space(S, t), jacobian_body(B, t)
        assert np.allclose(Js, Ad(fk_space(M, S, t)) @ Jb)
        assert np.linalg.matrix_rank(Js, 1e-9) == np.linalg.matrix_rank(Jb, 1e-9)
    print("barcha sinovlar o'tdi")

def chizma():
    """Bo'g'imlarning hissasi va asbob uzunligining ta'siri."""
    import matplotlib.pyplot as plt
    th = np.radians([30, -60, 90, -120, -90, 0]); J = jacobian_body(B, th); hissa = 1000*np.linalg.norm(J[3:]*dth, axis=0)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    b = ax1.bar([str(i) for i in range(1, 7)], hissa); ax1.bar_label(b, fmt="%.0f"); ax1.axhline(1000*v, color="black", ls="--", label=f"hammasi birga: {1000*v:.0f} mm/s")
    ax1.set_ylim(0, 270); ax1.axhline(250, color="tab:red", ls="--", label="chegara 250 mm/s"); ax1.set_xlabel("bo'g'im"); ax1.set_ylabel("flanetsning tezligi, mm/s"); ax1.set_title("har bo'g'im yakka o'zi"); ax1.legend(fontsize=8, loc="center right")
    L = np.linspace(0, 0.4, 201); tez = np.array([1000*np.linalg.norm(Vb[3:] + np.cross(Vb[:3], [0, 0, l])) for l in L]); Lc = 1000*np.interp(250, tez, L)
    ax2.plot(1000*L, tez, color="tab:purple"); ax2.axhline(250, color="tab:red", ls="--"); ax2.plot(Lc, 250, "o", color="tab:red"); ax2.annotate(f"{Lc:.0f} mm", (Lc, 250), (-45, 8), textcoords="offset points")
    ax2.set_xlabel("asbob uzunligi, mm"); ax2.set_ylabel("asbob uchining tezligi, mm/s"); ax2.set_title("o'sha harakat, turli asbob"); ax2.grid(alpha=0.3)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
