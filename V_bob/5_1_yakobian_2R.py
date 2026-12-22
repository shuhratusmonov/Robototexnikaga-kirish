"""5.1-paragraf. Tekis 2R manipulyatorning Yakobiani: (5.1)-(5.7).
Ishga tushirish: python 5_1_yakobian_2R.py  (numpy, matplotlib kerak)"""
import numpy as np

L1, L2 = 0.40, 0.30

def fk_2R(t1, t2):                                       # (5.2)
    return np.array([L1*np.cos(t1) + L2*np.cos(t1 + t2),
                     L1*np.sin(t1) + L2*np.sin(t1 + t2)])

def jacobian_2R(t1, t2):                                 # (5.3)
    s1, c1 = np.sin(t1), np.cos(t1)
    s12, c12 = np.sin(t1 + t2), np.cos(t1 + t2)
    return np.array([[-L1*s1 - L2*s12, -L2*s12],
                     [ L1*c1 + L2*c12,  L2*c12]])

def jacobian_numeric(t1, t2, h=1e-7):
    J = np.zeros((2, 2))
    for j in range(2):
        d = np.zeros(2); d[j] = h
        J[:, j] = (fk_2R(t1 + d[0], t2 + d[1]) - fk_2R(t1 - d[0], t2 - d[1])) / (2*h)
    return J

if __name__ == '__main__':
    th = np.radians([30, 60])
    J = jacobian_2R(*th)
    print('J =\n', J.round(4))
    v = J @ [0.5, -0.3]                                  # (5.1)
    print('asbob tezligi:', v.round(4), 'm/s, moduli', round(np.linalg.norm(v), 4))
    assert np.allclose(v, [-0.16, 0.1732], atol=1e-4)
    assert np.isclose(np.linalg.det(J), L1*L2*np.sin(th[1]))          # (5.5)
    dth = np.linalg.solve(J, [0.5, 0.0])                               # (5.6)
    print('0,5 m/s uchun bo\'g\'im tezliklari:', dth.round(4), 'rad/s')
    assert np.allclose(dth, [0, -1.6667], atol=1e-4)
    s2 = np.sin(th[1])                                                 # (5.7)
    Jinv = np.array([[L2*np.cos(th.sum()), L2*np.sin(th.sum())],
                     [-L1*np.cos(th[0]) - L2*np.cos(th.sum()), -L1*np.sin(th[0]) - L2*np.sin(th.sum())]]) / (L1*L2*s2)
    assert np.allclose(Jinv, np.linalg.inv(J))
    # J1 ustun uzunligi = koordinata boshidan asbob uchigacha masofa
    assert np.isclose(np.linalg.norm(J[:, 0]), np.linalg.norm(fk_2R(*th)))
    rng = np.random.default_rng(0)
    for _ in range(500):
        t = rng.uniform(-np.pi, np.pi, 2)
        assert np.allclose(jacobian_2R(*t), jacobian_numeric(*t), atol=1e-6)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        a = np.linspace(0, 2*np.pi, 200); circ = np.vstack([np.cos(a), np.sin(a)])
        fig, ax = plt.subplots(figsize=(5, 5))
        for t2 in (90, 45, 15):
            E = jacobian_2R(0, np.radians(t2)) @ circ
            ax.plot(*E, label=f'theta2 = {t2} grad')
        ax.set_aspect('equal'); ax.legend(); ax.set_xlabel('vx, m/s'); ax.set_ylabel('vy, m/s')
        fig.savefig('5_1_tezlik_ellipslari.png', dpi=150)
    except ImportError:
        pass
    print("barcha sinovlar o'tdi")
