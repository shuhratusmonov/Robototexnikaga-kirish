"""7.4-paragraf. Delta roboti: (7.15)-(7.16) teskari, (7.17) to'g'ri kinematika, ishchi fazo."""
import numpy as np
from parallel import delta_ik, delta_fk
if __name__ == '__main__':
    P = np.array([0.10, 0.05, -0.80]); th = delta_ik(P)
    print('yelka burchaklari:', np.degrees(th).round(3)); assert np.allclose(np.degrees(th), [16.711, 27.314, 35.392], atol=1e-3)
    assert np.allclose(delta_fk(th), P)
    assert np.allclose(np.degrees(delta_ik([0, 0, -0.8])), 25.363, atol=1e-3)
    rng = np.random.default_rng(0)
    for _ in range(200):                          # tasodifiy nuqtalarda IK -> FK
        Q = np.array([rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3), rng.uniform(-1.0, -0.7)])
        assert np.allclose(delta_fk(delta_ik(Q)), Q, atol=1e-9)
    # 25-305-25 mm sikli: yelka burchaklari profili
    for s in np.linspace(0, 1, 6):
        Q = np.array([-0.1525 + 0.305 * s, 0.25, -0.80 + 0.025 * np.sin(np.pi * s)])
        print(f's={s:.1f}', np.degrees(delta_ik(Q)).round(2))
    print('barcha sinovlar o\'tdi')
