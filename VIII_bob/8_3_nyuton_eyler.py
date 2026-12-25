"""8.3-paragraf. Nyuton-Eyler rekursiv algoritmi (8.23)-(8.28): tekshiruvlar."""
import numpy as np
from kin import Ad, Tinv, jacobian_body, fk_space
from dyn import rnea, lagrange_2r, model_2r, G_body, G0

def T(p):
    A = np.eye(4); A[:3, 3] = p; return A

def model_3r():
    """Fazoviy 3R (yelka-tirsak) robot: 1-o'q z, 2- va 3-o'qlar y; massa markazlari zvenolar o'rtasida."""
    h, L2, L3 = 0.40, 0.50, 0.40
    Mlist = [T([0, 0, h / 2]), T([L2 / 2, 0, h / 2]), T([L2 / 2 + L3 / 2, 0, 0]), T([L3 / 2, 0, 0])]
    Glist = [G_body(10, np.diag([0.15, 0.15, 0.05])), G_body(6, np.diag([0.01, 0.13, 0.13])), G_body(4, np.diag([0.005, 0.055, 0.055]))]
    Slist = [np.r_[0, 0, 1, 0, 0, 0], np.r_[0, 1, 0, -h, 0, 0], np.r_[0, 1, 0, -h, 0, L2]]
    Mee = T([L2 + L3, 0, h])
    return Mlist, Glist, [np.array(s, float) for s in Slist], Mee

if __name__ == '__main__':
    Ml, Gl, Sl = model_2r()
    th = np.radians([30, 45]); dth = np.array([1, -0.5]); ddth = np.array([2, 1.])
    tau = rnea(th, dth, ddth, G0, np.zeros(6), Ml, Gl, Sl)
    print('2R, RNEA:', tau.round(3))
    assert np.allclose(tau, [47.436, 4.400], atol=1e-3)
    rng = np.random.default_rng(3); err = 0
    for _ in range(200):
        th, dth, ddth = rng.uniform(-3, 3, 2), rng.normal(size=2), rng.normal(size=2)
        M, c, g = lagrange_2r(th, dth)
        err = max(err, np.abs(M @ ddth + c + g - rnea(th, dth, ddth, G0, np.zeros(6), Ml, Gl, Sl)).max())
    print('Lagranj bilan eng katta farq: %.1e N*m' % err); assert err < 1e-10
    # fazoviy 3R: statik tashqi kuch vinti -> tau = J_b^T F_tip (V bob)
    Ml3, Gl3, Sl3, Mee = model_3r()
    Blist = [Ad(Tinv(Mee)) @ s for s in Sl3]
    th = np.radians([20, -35, 60]); F = np.array([1.0, -2.0, 0.5, 30, -10, 50])
    t_tip = rnea(th, np.zeros(3), np.zeros(3), np.zeros(3), F, Ml3, Gl3, Sl3)
    assert np.allclose(t_tip, jacobian_body(Blist, th).T @ F)
    print('3R: tashqi kuch vinti momentlari', t_tip.round(3), '= J_b^T F')
    g3 = rnea(th, np.zeros(3), np.zeros(3), np.array([0, 0, -9.81]), np.zeros(6), Ml3, Gl3, Sl3)
    print('3R: gravitatsion momentlar', g3.round(3)); assert abs(g3[0]) < 1e-9     # 1-o'q vertikal
    print("barcha sinovlar o'tdi")

def chizma():
    """Harakat davomida ikki usulning momenti va 1-bo'g'im momentining tarkibi."""
    import matplotlib.pyplot as plt
    from dyn import quintic
    q0, q1, Tm = np.radians([30, 45]), np.radians([90, -30]), 1.0; t = np.linspace(0, Tm, 101); R, H = [], []
    for ti in t:
        s, ds, dds = quintic(Tm, ti); a, b, c_ = q0 + s*(q1 - q0), ds*(q1 - q0), dds*(q1 - q0)
        M, c, g = lagrange_2r(a, b); H.append([(M @ c_)[0], c[0], g[0]]); R.append(np.r_[rnea(a, b, c_, G0, np.zeros(6), Ml, Gl, Sl), M @ c_ + c + g])
    R, H = np.array(R), np.array(H); fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for j, c in ((0, "tab:blue"), (1, "tab:orange")): ax1.plot(t, R[:, 2 + j], color=c, label=f"{j+1}-bo'g'im, Lagranj"); ax1.plot(t[::8], R[::8, j], "o", color=c, mfc="white", label=f"{j+1}-bo'g'im, Nyuton-Eyler")
    ax1.set_title("ikki usul bir xil moment beradi")
    for j, (nom, c) in enumerate((("inersiya", "tab:blue"), ("markazdan qochma va Koriolis", "tab:green"), ("og'irlik", "tab:red"))): ax2.plot(t, H[:, j], color=c, label=nom)
    ax2.plot(t, H.sum(1), "k--", label="yig'indi"); ax2.set_title("1-bo'g'im momenti nimadan yig'iladi")
    for ax in (ax1, ax2): ax.set_xlabel("vaqt, s"); ax.set_ylabel("moment, N*m"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
