"""6.2-paragraf. Tekis 2R va 3R manipulyatorlar: (6.4)-(6.7)."""
import numpy as np
from ik_planar import ik_2R, fk_2R, ik_3R, fk_3R, wrap

if __name__ == '__main__':
    for e in (1, -1):
        th = ik_3R(0.50, 0.35, np.radians(30), e)
        print('3R yechim:', np.degrees(th).round(2))
        assert np.allclose(fk_3R(th), [0.50, 0.35, np.radians(30)])
    assert np.allclose(np.degrees(ik_3R(0.50, 0.35, np.radians(30), 1)), [0.04, 87.40, -57.44], atol=0.01)
    try:
        ik_2R(0.9, 0.0)
        raise AssertionError
    except ValueError as err:
        print('kutilgan xato:', err)
    rng = np.random.default_rng(1)
    for _ in range(1000):
        t = rng.uniform(-np.pi, np.pi, 3); x, y, phi = fk_3R(t)
        cand = [ik_3R(x, y, phi, e) for e in (1, -1)]
        assert any(np.allclose(wrap(c - t), 0, atol=1e-7) for c in cand)
    print("barcha sinovlar o'tdi")
