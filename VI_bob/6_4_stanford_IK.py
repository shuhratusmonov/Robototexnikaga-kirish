"""6.4-paragraf. Stanford turidagi robot uchun analitik teskari kinematika: (6.15), (6.16)."""
import numpy as np
from kin import fk_space
from stanford import M, S, ik_stanford, STROKE
from ik_planar import wrap

if __name__ == '__main__':
    Tsd = np.array([[1, 0, 0, 0.60], [0, -1, 0, 0.20], [0, 0, -1, 0.30], [0, 0, 0, 1.]])
    for arm in (1, -1):
        for wrist in (1, -1):
            th = ik_stanford(Tsd, arm, wrist)
            assert np.allclose(fk_space(M, S, th), Tsd)
            print(arm, wrist, np.degrees(wrap(th[[0, 1, 3, 4, 5]])).round(2), 'theta3 =', round(th[2], 4), 'm')
    assert np.isclose(ik_stanford(Tsd)[2], 0.3230, atol=1e-4)
    far = Tsd.copy(); far[:3, 3] = [1.5, 0.2, 0.3]
    assert ik_stanford(far) is None; print("(1,5; 0,2; 0,3) nuqta: yechim yo'q (yo'l chegarasi)")
    rng = np.random.default_rng(3)
    for _ in range(500):
        t = np.r_[rng.uniform(-np.pi, np.pi, 2), rng.uniform(*STROKE), rng.uniform(-np.pi, np.pi, 3)]
        T = fk_space(M, S, t)
        cand = [ik_stanford(T, a, w) for a in (1, -1) for w in (1, -1)]
        cand = [c for c in cand if c is not None]
        assert all(np.allclose(fk_space(M, S, c), T) for c in cand)
        assert any(np.allclose(np.r_[wrap(c[[0, 1]] - t[[0, 1]]), c[2] - t[2], wrap(c[3:] - t[3:])], 0, atol=1e-6) for c in cand)
    for t5 in (0, np.pi):                                                 # bilak singulyarliklari
        T = fk_space(M, S, np.array([0.3, 0.5, 0.2, 0.4, t5, 0.3]))
        assert np.allclose(fk_space(M, S, ik_stanford(T)), T)
    print("barcha sinovlar o'tdi")
