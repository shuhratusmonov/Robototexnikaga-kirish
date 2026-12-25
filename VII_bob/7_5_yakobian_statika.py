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

def chizma():
    """3xRPR tayanch kuchlari va Styuart-Goff platformasi oyoqlaridagi kuch."""
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2)); f = np.linalg.solve(Ji.T, [0, 50.0, 0])
    Q = x[:2] + (rot2(x[2]) @ B3.T).T; ax1.fill(Q[:, 0], Q[:, 1], color="tab:green", alpha=0.35)
    for a, q, k in zip(A3, Q, f):
        ax1.plot(*np.array([a, q]).T, lw=2 + abs(k)/8, color="tab:red" if k > 0 else "tab:blue"); ax1.plot(*a, "ks"); m = (a + q)/2; ax1.text(m[0] + 0.02, m[1], f"{k:.1f} N", bbox=dict(fc="white", ec="none", alpha=0.8))
    ax1.annotate("", x[:2] + [0, 0.15], x[:2], arrowprops=dict(arrowstyle="->", lw=2.5)); ax1.text(x[0] + 0.02, x[1] + 0.12, "50 N")
    ax1.set_ylim(-0.08, 0.78); ax1.set_aspect("equal"); ax1.set_xlabel("x, m"); ax1.set_ylabel("y, m"); ax1.set_title("3xRPR: qizil - itaradi, ko'k - tortadi")
    k = np.arange(1, 7); ax2.bar(k - 0.2, f0, 0.4, label="uy holati"); ax2.bar(k + 0.2, f1, 0.4, color="tab:orange", label="og'gan holat"); ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel("oyoq raqami"); ax2.set_ylabel("silindr kuchi, N"); ax2.set_title("Styuart-Goff: 2000 N tik yuk"); ax2.legend()
    fig.tight_layout(); plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
