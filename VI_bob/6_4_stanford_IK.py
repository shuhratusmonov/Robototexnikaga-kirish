"""6.4-paragraf. Stanford turidagi robot uchun analitik teskari kinematika: (6.15), (6.16)."""
import numpy as np
from kin import fk_space
from stanford import M, S, ik_stanford, STROKE
from ik_planar import wrap

if __name__ == '__main__':
    Tsd = np.array([[1, 0, 0, 0.60], [0, -1, 0, 0.20], [0, 0, -1, 0.30], [0, 0, 0, 1.]])
    for arm in (1, -1):
        for wrist in (1, -1):
            th = ik_stanford(Tsd, arm, wrist)
            assert np.allclose(fk_space(M, S, th), Tsd)
            print(arm, wrist, np.degrees(wrap(th[[0, 1, 3, 4, 5]])).round(2), 'theta3 =', round(th[2], 4), 'm')
    assert np.isclose(ik_stanford(Tsd)[2], 0.3230, atol=1e-4)
    far = Tsd.copy(); far[:3, 3] = [1.5, 0.2, 0.3]
    assert ik_stanford(far) is None; print("(1,5; 0,2; 0,3) nuqta: yechim yo'q (yo'l chegarasi)")
    rng = np.random.default_rng(3)
    for _ in range(500):
        t = np.r_[rng.uniform(-np.pi, np.pi, 2), rng.uniform(*STROKE), rng.uniform(-np.pi, np.pi, 3)]
        T = fk_space(M, S, t)
        cand = [ik_stanford(T, a, w) for a in (1, -1) for w in (1, -1)]
        cand = [c for c in cand if c is not None]
        assert all(np.allclose(fk_space(M, S, c), T) for c in cand)
        assert any(np.allclose(np.r_[wrap(c[[0, 1]] - t[[0, 1]]), c[2] - t[2], wrap(c[3:] - t[3:])], 0, atol=1e-6) for c in cand)
    for t5 in (0, np.pi):                                                 # bilak singulyarliklari
        T = fk_space(M, S, np.array([0.3, 0.5, 0.2, 0.4, t5, 0.3]))
        assert np.allclose(fk_space(M, S, ik_stanford(T)), T)
    print("barcha sinovlar o'tdi")

def chizma():
    """Ikki qo'l yechimi va yetish sohasi."""
    import matplotlib.pyplot as plt
    from stanford import H, D_OFF, L0
    fig = plt.figure(figsize=(15, 5)); rang = ["gray", "gray", "tab:blue", "tab:orange", "tab:green"]
    for j, arm in enumerate((1, -1)):
        th = ik_stanford(Tsd, arm); Q = [(0, (0, 0, 0)), (0, (0, 0, H)), (1, (0, D_OFF, H)), (2, (L0, D_OFF, H)), (3, (L0, D_OFF, H)), (6, tuple(M[:3, 3]))]
        q = np.array([(fk_space(np.eye(4), S[:k], th[:k]) @ [*r, 1])[:3] for k, r in Q]); assert np.allclose(q[-1], Tsd[:3, 3])
        ax = fig.add_subplot(1, 3, j + 1, projection="3d")
        for a, b, c in zip(q[:-1], q[1:], rang): ax.plot(*np.array([a, b]).T, color=c, lw=5)
        ax.plot(*q.T, "ko", ms=4); ax.plot(*q[-1], "o", color="tab:red", ms=8); ax.plot(q[:, 0], q[:, 1], 0, color="lightgray", lw=2)
        ax.set_xlim(-0.4, 0.7); ax.set_ylim(-0.4, 0.7); ax.set_zlim(0, 1.0); ax.set_xlabel("x, m"); ax.set_ylabel("y, m"); ax.set_zlabel("z, m")
        ax.set_title(f"yelka {'oldinda' if arm > 0 else 'orqada'}, uzayish theta3 = {th[2]:.3f} m", fontsize=10)
    ax = fig.add_subplot(1, 3, 3); a = np.linspace(0, 2*np.pi, 300); lo, hi = L0 + STROKE[0], L0 + STROKE[1]
    ax.fill(hi*np.cos(a), hi*np.sin(a), color="tab:blue", alpha=0.25, label="bilak yetadi"); ax.fill(lo*np.cos(a), lo*np.sin(a), color="white"); ax.plot(lo*np.cos(a), lo*np.sin(a), "--", color="gray", lw=1)
    for T, c, nom in ((Tsd, "tab:green", "yechim bor"), (far, "tab:red", "yetmaydi")):
        w = T[:3, 3] - 0.10*T[:3, 2]; ax.plot(np.sqrt(w[0]**2 + w[1]**2 - D_OFF**2), w[2] - H, "o", color=c, ms=9, label=nom)
    ax.plot(0, 0, "ks"); ax.set_aspect("equal"); ax.set_xlabel("qo'l bo'ylab r, m"); ax.set_ylabel("yelkadan balandlik s, m"); ax.set_title("qo'l tekisligidagi yetish sohasi"); ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout(w_pad=3); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
