"""5.2-paragraf. SCARA robotining fazoviy Yakobiani: (5.9)-(5.13)."""
import numpy as np
from kin import screw_rev, screw_pri, fk_space, jacobian_space, log6, Tinv

a1, a2, h0, lt = 0.325, 0.275, 0.40, 0.10
M = np.array([[1, 0, 0, a1 + a2], [0, -1, 0, 0], [0, 0, -1, h0 - lt], [0, 0, 0, 1.]])   # (4.16)
S = [screw_rev([0, 0, 1], [0, 0, 0]), screw_rev([0, 0, 1], [a1, 0, 0]),
     screw_pri([0, 0, -1]), screw_rev([0, 0, -1], [a1 + a2, 0, 0])]

def js_geometric(th):
    """(5.13): bo'g'im o'qlarining joriy holatidan yozilgan J_s."""
    x, y = fk_space(M, S, th)[:2, 3]
    s1, c1 = np.sin(th[0]), np.cos(th[0])
    return np.array([[0, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, -1],
                     [0, a1*s1, 0, -y], [0, -a1*c1, 0, x], [0, 0, -1, 0]])

def js_numeric(th, h=1e-6):
    J = np.zeros((6, 4)); T0 = fk_space(M, S, th)
    for j in range(4):
        d = np.zeros(4); d[j] = h
        J[:, j] = log6(fk_space(M, S, np.add(th, d)) @ Tinv(T0)) / h    # (5.8)
    return J

if __name__ == '__main__':
    th = [np.radians(30), np.radians(60), 0.08, np.radians(45)]
    Js = jacobian_space(S, th)                                         # (5.11)
    print('J_s =\n', Js.round(4))
    assert np.allclose(Js, js_geometric(th))
    assert np.allclose(Js, js_numeric(th), atol=1e-5)
    Vs = Js @ [1.0, -0.5, 0.1, 2.0]                                    # (5.10)
    p = fk_space(M, S, th)[:3, 3]
    p_dot = Vs[3:] + np.cross(Vs[:3], p)                               # (5.9)
    print('V_s =', Vs.round(4)); print('asbob uchi tezligi:', p_dot.round(4), 'm/s')
    assert np.allclose(Vs, [0, 0, -1.5, -0.9563, 0.7036, -0.1], atol=1e-4)
    assert np.allclose(p_dot, [-0.3, 0.2815, -0.1], atol=1e-4)
    rng = np.random.default_rng(1)
    for _ in range(200):
        t = np.r_[rng.uniform(-2, 2, 2), rng.uniform(0, 0.15), rng.uniform(-3, 3)]
        assert np.allclose(jacobian_space(S, t), js_geometric(t))
        assert np.linalg.matrix_rank(jacobian_space(S, t)) <= 4
    print("barcha sinovlar o'tdi")

def chizma():
    """Har bo'g'imning asbob uchi tezligiga hissasi, yuqoridan."""
    import matplotlib.pyplot as plt
    E = a1*np.array([np.cos(th[0]), np.sin(th[0])]); dth = np.array([1.0, -0.5, 0.1, 2.0])
    v = np.array([(Js[3:, j] + np.cross(Js[:3, j], p))*dth[j] for j in range(4)]); assert np.allclose(v.sum(0), p_dot)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2))
    ax1.plot([0, E[0]], [0, E[1]], lw=8, color="tab:blue", solid_capstyle="round"); ax1.plot([E[0], p[0]], [E[1], p[1]], lw=8, color="tab:orange", solid_capstyle="round"); ax1.plot([0, E[0], p[0]], [0, E[1], p[1]], "ko")
    q = p[:2].copy()
    for j, c in ((0, "tab:blue"), (1, "tab:orange")):
        w = 0.5*v[j, :2]; ax1.annotate("", q + w, q, arrowprops=dict(arrowstyle="->", color=c, lw=2.5)); ax1.plot([], [], color=c, label=f"{j+1}-bo'g'im hissasi {np.linalg.norm(v[j, :2]):.2f} m/s"); q = q + w
    ax1.annotate("", q, p[:2], arrowprops=dict(arrowstyle="->", color="black", lw=2.5)); ax1.plot([], [], color="black", label=f"yig'indi {np.linalg.norm(p_dot[:2]):.2f} m/s")
    ax1.set_xlim(-0.15, 0.65); ax1.set_ylim(-0.1, 0.75); ax1.set_aspect("equal"); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m"); ax1.set_title("tezliklar vektor kabi qo'shiladi"); ax1.legend(fontsize=8, loc="lower right"); ax1.grid(alpha=0.3)
    k = np.arange(4)
    for i, (n, c) in enumerate(zip("xyz", ("#D4481A", "tab:green", "tab:blue"))): ax2.bar(k + 0.26*(i - 1), v[:, i], 0.26, color=c, label=f"v{n}")
    ax2.axhline(0, color="black", lw=0.8); ax2.set_xticks(k, [f"{j+1}-bo'g'im" for j in k]); ax2.set_ylabel("uch tezligiga hissa, m/s"); ax2.set_title("4-bo'g'im uchni siljitmaydi, faqat buradi"); ax2.legend()
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
