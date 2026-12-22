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
