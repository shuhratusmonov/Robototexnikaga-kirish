"""8.2-paragraf. Qattiq jism: inersiya tenzori, Shteyner teoremasi, Nyuton-Eyler (8.13)-(8.22)."""
import numpy as np
from kin import Ad, skew
from dyn import G_body, steiner, ad

def cuboid(m, a, b, c):
    """8.2-jadval: parallelepipedning massa markazidagi inersiyasi."""
    return m / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])

if __name__ == '__main__':
    m = 6.0; I = cuboid(m, 0.30, 0.20, 0.10); q = np.array([0, 0, 0.12])
    If = steiner(I, m, q)                                               # (8.15)
    w, dw = np.array([1, 0, 2.]), np.array([0, 0, 4.])
    K = 0.5 * w @ I @ w; mb = I @ dw + np.cross(w, I @ w)               # (8.16)-(8.17)
    print('I_c =', np.diag(I), ' I_f =', np.diag(If).round(4), ' K =', K, ' m_b =', mb)
    assert np.allclose(np.diag(I), [0.025, 0.05, 0.065]) and np.allclose(np.diag(If), [0.1114, 0.1364, 0.065])
    assert np.isclose(K, 0.1425) and np.allclose(mb, [0, -0.08, 0.26])
    # (8.21): tezlik va kuch vintlari ko'rinishi massa markazida
    Gb = G_body(m, I); V = np.r_[w, 0.3, 0, 0]; dV = np.r_[dw, 0, 0, 0]
    F = Gb @ dV - ad(V).T @ Gb @ V
    assert np.allclose(F[:3], mb) and np.allclose(F[3:], m * (dV[3:] + np.cross(w, V[3:])))
    assert np.isclose(0.5 * V @ Gb @ V, K + 0.5 * m * 0.09)                     # (8.19)
    # (8.22): flanets tizimida G_a; T_ba -- {a} ning {b} dagi ko'rinishi
    Tba = np.eye(4); Tba[:3, 3] = -q                                    # flanets massa markazidan -q da
    Ga = Ad(Tba).T @ Gb @ Ad(Tba)
    assert np.allclose(Ga[:3, :3], If)                                  # Shteyner bilan mos
    Fa = Ga @ (np.linalg.inv(Ad(Tba)) @ dV) - ad(np.linalg.inv(Ad(Tba)) @ V).T @ Ga @ (np.linalg.inv(Ad(Tba)) @ V)
    assert np.allclose(Fa, Ad(Tba).T @ F)                               # kuch vinti bir xil jismni tavsiflaydi
    ev = np.linalg.eigvalsh(If); assert ev[0] + ev[1] >= ev[2]          # uchburchak tengsizligi
    print("barcha sinovlar o'tdi")
