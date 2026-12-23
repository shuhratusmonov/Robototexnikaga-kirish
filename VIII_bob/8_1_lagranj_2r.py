"""8.1-paragraf. Vertikal 2R manipulyator: Lagranj tenglamalari (8.8)-(8.12)."""
import numpy as np
from dyn import lagrange_2r, P2R

def christoffel_c(th, dth, p=P2R, e=1e-6):
    """(8.11): c_i = sum Gamma_ijk dth_j dth_k, M ning sonli hosilalari orqali."""
    n = 2; dM = np.zeros((n, n, n))
    for k in range(n):
        d = np.zeros(n); d[k] = e
        dM[:, :, k] = (lagrange_2r(th + d, dth, p)[0] - lagrange_2r(th - d, dth, p)[0]) / (2 * e)
    G = 0.5 * (dM + dM.transpose(0, 2, 1) - dM.transpose(2, 1, 0))     # Gamma_ijk
    return np.einsum('ijk,j,k->i', G, dth, dth), np.einsum('ijk,k->ij', G, dth)

if __name__ == '__main__':
    th = np.radians([30, 45]); dth = np.array([1, -0.5]); ddth = np.array([2, 1.])
    M, c, g = lagrange_2r(th, dth)
    tau = M @ ddth + c + g
    print('M =\n', M.round(4)); print('c =', c.round(4), ' g =', g.round(4), ' tau =', tau.round(3))
    print('hissalar, %:', (100 * np.abs(np.c_[M @ ddth, c, g]) / np.abs(tau)[:, None]).round(1))
    assert np.allclose(tau, [47.436, 4.400], atol=1e-3)
    assert np.allclose(lagrange_2r([0, 0], [0, 0])[2], [53.955, 9.81], atol=1e-3)
    rng = np.random.default_rng(0)
    for _ in range(200):                                              # xossalar
        th, dth = rng.uniform(-np.pi, np.pi, 2), rng.normal(size=2)
        M, c, _ = lagrange_2r(th, dth)
        assert np.allclose(M, M.T) and np.all(np.linalg.eigvalsh(M) > 0)
        cc, C = christoffel_c(th, dth); assert np.allclose(cc, c, atol=1e-6)
        dt = 1e-6; Md = (lagrange_2r(th + dth * dt, dth)[0] - lagrange_2r(th - dth * dt, dth)[0]) / (2 * dt)
        S = Md - 2 * C; assert np.allclose(S, -S.T, atol=1e-6)          # (8.12)
    print("barcha sinovlar o'tdi")

def chizma():
    """Massa matritsasining tirsak burchagiga va gravitatsiya momentlarining yelka burchagiga bog'liqligi."""
    import matplotlib.pyplot as plt
    q = np.linspace(-180, 180, 181)
    M = np.array([lagrange_2r(np.radians([0, a]), [0, 0])[0] for a in q])
    g = np.array([lagrange_2r(np.radians([a, 0]), [0, 0])[2] for a in q])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, j, nom in ((0, 0, "m11"), (0, 1, "m12"), (1, 1, "m22")): ax1.plot(q, M[:, i, j], label=nom)
    ax1.set_xlabel("theta2, grad"); ax1.set_ylabel("massa matritsasi elementlari, kg·m²"); ax1.legend()
    for i in range(2): ax2.plot(q, g[:, i], label=f"g{i + 1}")
    ax2.set_xlabel("theta1, grad (theta2 = 0)"); ax2.set_ylabel("gravitatsiya momenti, N·m"); ax2.legend()
    plt.show()

if __name__ == '__main__':
    try:
        chizma()
    except ImportError:
        print("chizma uchun matplotlib kerak: pip install matplotlib")
