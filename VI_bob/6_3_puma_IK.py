"""6.3-paragraf. PUMA turidagi robot uchun analitik teskari kinematika: (6.8)-(6.14), 6.4-jadval."""
import numpy as np
from kin import fk_space
from puma import M, S, all_solutions, ik_puma
from ik_planar import wrap

if __name__ == '__main__':
    Tsd = np.array([[1, 0, 0, 0.60], [0, -1, 0, 0.20], [0, 0, -1, 0.30], [0, 0, 0, 1.]])
    sols = all_solutions(Tsd)
    print("qo'l tirsak bilak   theta1..theta6 (grad)")
    for arm, elbow, wrist, th in sols:
        assert np.allclose(fk_space(M, S, th), Tsd)
        print(f'{arm:3d} {elbow:5d} {wrist:5d}  ', np.degrees(wrap(th)).round(2))
    assert len(sols) == 8
    ok = [s for s in sols if -200 <= np.degrees(s[3][1]) <= 60]
    print('theta2 chegarasi ichida:', len(ok), 'ta yechim'); assert len(ok) == 6
    rng = np.random.default_rng(2)
    for _ in range(500):
        t = rng.uniform(-np.pi, np.pi, 6); T = fk_space(M, S, t)
        found = [s[3] for s in all_solutions(T)]
        assert all(np.allclose(fk_space(M, S, f), T) for f in found)
        assert any(np.allclose(wrap(f - t), 0, atol=1e-6) for f in found)
    t = np.radians([20, 30, 40, 25, 0, 15]); T = fk_space(M, S, t)        # bilak singulyarligi
    th = ik_puma(T, (1, 1), 1); assert np.allclose(fk_space(M, S, th), T)
    print('theta5 = 0 da: theta4 + theta6 =', np.degrees(th[3] + th[5]).round(2), '(40 bo\'lishi kerak)')
    t = np.radians([20, 30, 40, 25, 180, 15]); T = fk_space(M, S, t)      # ikkinchi singulyarlik: theta5 = 180
    assert all(np.allclose(fk_space(M, S, f[3]), T) for f in all_solutions(T))
    print("barcha sinovlar o'tdi")
