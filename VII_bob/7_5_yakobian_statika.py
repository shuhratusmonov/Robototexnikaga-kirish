"""7.5-paragraf. (7.18)-(7.25): Yakobianlar va statika, sonli tekshirish bilan."""
import numpy as np
from parallel import *
if __name__ == '__main__':
    x = np.array([0.40, 0.30, np.radians(10)]); Ji = rpr_Jinv(x); e = 1e-7
    Jn = np.column_stack([(rpr_ik(x + e*np.eye(3)[k]) - rpr_ik(x)) / e for k in range(3)])
    assert np.allclose(Jn, Ji, atol=1e-5); print('3xRPR J_inv:\n', Ji.round(4))
    print('rho_dot:', (Ji @ [0.1, 0, 0.5]).round(4), ' f:', np.linalg.solve(Ji.T, [0, 50.0, 0]).round(2))
    p, R = np.array([0.05, -0.03, 0.65]), rpy(*np.radians([5, -3, 10])); J6 = sg_Jinv(p, R)
    for k in range(6):                            # Styuart-Goff: sonli tekshirish
        d = e*np.eye(6)[k]; dr = (sg_ik(p + d[3:], expso3(d[:3]) @ R) - sg_ik(p, R)) / e
        assert np.allclose(dr, J6[:, k], atol=1e-5)
    F = np.array([0, 0, 0, 0, 0, 2000.0])
    f0 = np.linalg.solve(sg_Jinv(np.array([0, 0, H0]), np.eye(3)).T, F); f1 = np.linalg.solve(J6.T, F)
    print('tayanch kuchlari, N: uy', f0.round(1), ' og\'gan', f1.round(1)); assert np.allclose(f0, 375.2, atol=0.1)
    P = np.array([0.10, 0.05, -0.80]); J, A, B = delta_J(P); th = delta_ik(P)
    Jn = np.column_stack([(delta_fk(th + e*np.eye(3)[k]) - delta_fk(th)) / e for k in range(3)])
    assert np.allclose(Jn, J, atol=1e-5)
    print('Delta th_dot:', np.linalg.solve(J, [3.0, 0, 0]).round(2), ' tau:', (J.T @ [0, 0, -14.7]).round(2))
    print('barcha sinovlar o\'tdi')
