"""9.1-paragraf. Yo'l va trayektoriya: bo'g'im fazosidagi va dekart fazosidagi to'g'ri chiziqlar (9.3)-(9.6)."""
import numpy as np
from traj import fk2r, ik2r, screw_path, decoupled_path

A, B = np.array([0.7, 0.1]), np.array([0.1, 0.6])

def deviation(P, A, B):
    """Nuqtalarning AB to'g'ri chiziqdan masofasi."""
    e = (B - A) / np.linalg.norm(B - A)
    return np.abs(e[0] * (P[:, 1] - A[1]) - e[1] * (P[:, 0] - A[0]))

def Rz(a):
    c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])

if __name__ == '__main__':
    qa, qb = ik2r(*A), ik2r(*B)
    print('theta_A =', np.degrees(qa).round(2), ' theta_B =', np.degrees(qb).round(2))
    s = np.linspace(0, 1, 1001)
    P = np.array([fk2r(qa + si * (qb - qa)) for si in s])               # (9.3)
    dv = deviation(P, A, B); k = np.argmax(dv)
    print(f'bo\'g\'im fazosidagi chiziq: eng katta og\'ish {1e3*dv[k]:.0f} mm (s = {s[k]:.2f})')
    assert np.isclose(dv[k], 0.1316, atol=5e-4)
    Q = np.array([ik2r(*(A + si * (B - A))) for si in s])                # (9.4)
    print('dekart chiziq: theta2 oralig\'i', np.degrees(Q[:, 1].min()).round(2), '...', np.degrees(Q[:, 1].max()).round(2))
    assert np.isclose(np.degrees(Q[:, 1].max()), 109.64, atol=0.01)
    assert np.allclose([fk2r(q) for q in Q], A + s[:, None] * (B - A), atol=1e-9)
    Xs = np.eye(4); Xs[:3, 3] = [0.5, 0, 0.3]
    Xe = np.eye(4); Xe[:3, :3] = Rz(np.pi / 2); Xe[:3, 3] = [0, 0.5, 0.3]
    ps, pd = screw_path(Xs, Xe, 0.5)[:3, 3], decoupled_path(Xs, Xe, 0.5)[:3, 3]
    print('s = 0,5: vint bo\'yicha', ps.round(4), ' ajratilgan', pd.round(4))
    assert np.allclose(ps, [0.3536, 0.3536, 0.3], atol=1e-4) and np.allclose(pd, [0.25, 0.25, 0.3])
    assert np.allclose(screw_path(Xs, Xe, 1.0), Xe, atol=1e-9) and np.allclose(decoupled_path(Xs, Xe, 1.0), Xe, atol=1e-9)
    print("barcha sinovlar o'tdi")
