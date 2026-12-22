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
