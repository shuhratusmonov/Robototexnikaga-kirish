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
